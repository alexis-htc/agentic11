# Document Assistant - Implementation Writeup

## Architecture & Routing Decisions

### Multi-Agent Graph Architecture

The Document Assistant uses **LangGraph** to implement a multi-agent workflow as a directed state graph. Each "agent" is a node function that receives the shared `AgentState`, performs work, and returns state updates. The architecture separates concerns cleanly:

```
Entry --> classify_intent --> [qa_agent | summarization_agent | calculation_agent] --> update_memory --> END
```

### Why LangGraph over a Linear Chain?

A single monolithic chain would mix prompt logic for Q&A, summarization, and calculation. By splitting into specialized nodes:

1. Each agent gets a focused system prompt tailored to its task
2. The LLM only sees tools/instructions relevant to the current intent
3. New agents can be added without modifying existing ones
4. The routing logic is explicit and testable

### Routing via Intent Classification

The `classify_intent` node is the entry point. It uses **structured output** (`llm.with_structured_output(UserIntent)`) to force the LLM to return a typed classification:

```python
class UserIntent(BaseModel):
    intent_type: Literal["qa", "summarization", "calculation", "unknown"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
```

The `next_step` field in state drives conditional routing:

```python
workflow.add_conditional_edges(
    "classify_intent",
    should_continue,  # reads state["next_step"]
    {
        "qa_agent": "qa_agent",
        "summarization_agent": "summarization_agent",
        "calculation_agent": "calculation_agent",
        "end": END
    }
)
```

This means the graph dynamically chooses which agent to invoke based on the LLM's classification of the user's message.

### Agent Node Pattern

All three agent nodes (`qa_agent`, `summarization_agent`, `calculation_agent`) follow an identical pattern:

1. Extract `llm` and `tools` from the runtime config
2. Get the appropriate prompt template via `get_chat_prompt_template(intent_type)`
3. Format the prompt with user input and chat history
4. Invoke a ReAct agent (`create_react_agent`) with the structured response schema
5. Return updated state with messages, tools_used, actions_taken, and next_step

This consistency makes the system predictable and easy to extend.

### Tool Architecture

Tools are created via factory functions (`create_calculator_tool`, `create_document_search_tool`, etc.) that close over shared dependencies (the retriever and logger). Each tool uses the `@tool` decorator, making them callable by the LLM through LangChain's tool-calling protocol.

Available tools:
- `calculator` - Evaluates safe mathematical expressions
- `document_search` - Searches documents by keyword, type, or amount
- `document_reader` - Reads full content of a specific document by ID
- `document_statistics` - Returns aggregate statistics about the document collection

---

## State & Memory

### AgentState (TypedDict with Reducers)

The `AgentState` is a `TypedDict` that flows through all nodes:

```python
class AgentState(TypedDict):
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]  # appends new messages
    intent: Optional[UserIntent]
    next_step: str
    conversation_summary: str
    active_documents: Optional[List[str]]
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]
    session_id: Optional[str]
    user_id: Optional[str]
    actions_taken: Annotated[List[str], operator.add]  # accumulates across nodes
```

Key design decisions:

- **`messages` uses `add_messages` reducer**: New messages are appended to the list rather than replacing it. This preserves full conversation history across graph traversals.
- **`actions_taken` uses `operator.add` reducer**: Each node appends its name (e.g., `["classify_intent"]`), so after a full traversal you get `["classify_intent", "qa_agent", "update_memory"]`. This provides an audit trail of which nodes executed.
- **Other fields use replacement semantics**: Fields like `intent`, `next_step`, and `current_response` are overwritten by each node that sets them.

### InMemorySaver Checkpointer

The workflow is compiled with `InMemorySaver()`:

```python
return workflow.compile(checkpointer=InMemorySaver())
```

This persists state across multiple `invoke()` calls for the same `thread_id`. When the user sends a second message in the same session, the checkpointer restores the previous state (including all accumulated `messages`), so the agent has full conversation context.

The `thread_id` is set to the session's unique ID in the config:

```python
config = {
    "configurable": {
        "thread_id": self.current_session.session_id,
        "llm": self.llm,
        "tools": self.tools,
    }
}
```

### Session Persistence (File-Based)

Beyond the in-memory checkpointer, the `DocumentAssistant` class saves session metadata to JSON files in `./sessions/`:

- Each session file contains: session_id, user_id, conversation_history, document_context, timestamps
- Sessions can be resumed by loading the file and restoring the `SessionState` object
- The `document_context` field tracks which documents have been referenced across the entire session

### update_memory Node

After every agent response, the `update_memory` node summarizes the conversation and identifies active documents:

```python
structured_llm = llm.with_structured_output(UpdateMemoryResponse)
response = structured_llm.invoke(prompt_with_history)
return {
    "conversation_summary": response.summary,
    "active_documents": response.document_ids,
    "actions_taken": ["update_memory"],
    "next_step": "end",
}
```

This keeps the `conversation_summary` current for future turns and maintains a running list of documents the user is discussing.

---

## Structured Output

### Why Structured Output?

Instead of parsing free-text LLM responses with regex or string manipulation, this project uses Pydantic schemas with `llm.with_structured_output(Schema)`. This guarantees:

1. **Type safety**: Responses always match the expected schema
2. **Validation**: Pydantic enforces constraints (e.g., `confidence` between 0 and 1)
3. **Predictable downstream code**: No need for error-prone string parsing

### Schemas Used

| Schema | Purpose | Key Fields |
|--------|---------|------------|
| `UserIntent` | Intent classification | `intent_type` (Literal), `confidence`, `reasoning` |
| `AnswerResponse` | Q&A agent output | `question`, `answer`, `sources`, `confidence`, `timestamp` |
| `SummarizationResponse` | Summary agent output | `summary`, `key_points`, `document_ids`, `original_length` |
| `CalculationResponse` | Calculation agent output | `expression`, `result`, `explanation`, `units` |
| `UpdateMemoryResponse` | Memory node output | `summary`, `document_ids` |

### Enforcement Mechanism

Each agent node enforces its schema via the `invoke_react_agent` helper:

```python
agent = create_react_agent(
    model=llm_with_tools,
    tools=tools,
    response_format=response_schema,  # Forces structured output
)
```

The `response_format` parameter tells LangGraph's ReAct agent to produce output conforming to the given Pydantic model. If the LLM returns malformed data, Pydantic raises a `ValidationError` rather than silently passing bad data downstream.

### Validation Examples

```python
# Valid - passes validation
AnswerResponse(question="What is X?", answer="X is Y", confidence=0.85)

# Invalid - confidence > 1.0, raises ValidationError
AnswerResponse(question="What is X?", answer="X is Y", confidence=1.5)

# Invalid - intent_type not in allowed values, raises ValidationError
UserIntent(intent_type="invalid", confidence=0.8, reasoning="test")
```

---

## Example Conversations

The following examples show real interactions from a live session (session ID: `e167ec2b-b9f4-449b-ab56-001d656e8c38`). All outputs were generated by GPT-4o via the Vocareum endpoint. Note that `tools_used` is scoped to the current turn only (not accumulated from prior turns).

### Example 1: Q&A Intent

```
User: What services are listed in invoice INV-001 and what are their individual costs?

[classify_intent]
  Intent: qa (confidence: 0.85)
  Reasoning: The user's request primarily seeks information about the services
  listed in a specific invoice, which aligns with the 'qa' category. However,
  the mention of 'individual costs' introduces a slight ambiguity, as it could
  imply a need for calculation. Despite this, the core of the request is
  informational, focusing on the details of the invoice rather than performing
  a calculation, leading to a high confidence classification as 'qa'.
  Next step: qa_agent

[qa_agent]
  Tools used (this turn): document_reader(doc_id="INV-001")
  Structured output schema: AnswerResponse

  Response:
  The services listed in invoice INV-001 and their individual costs are:
  - Consulting Services: $5,000
  - Software Development: $12,500
  - Support & Maintenance: $2,500

[update_memory]
  Summary: The conversation focused on the details of invoice INV-001,
  specifically the services listed and their individual costs.
  Sources: ["INV-001"]

Actions taken: ['classify_intent', 'qa_agent', 'update_memory']
```

### Example 2: Summarization Intent

```
User: Summarize the service agreement contract CON-001. Include key points about
      the parties, services, duration and costs.

[classify_intent]
  Intent: summarization (confidence: 0.95)
  Reasoning: The user's request is to 'summarize the service agreement contract
  CON-001' and 'include key points about the parties, services, duration, and
  costs.' This aligns with the 'summarization' category, as it involves
  extracting key points from a document without requiring any calculations.
  The request is clear and specific, leading to a high confidence score.
  Next step: summarization_agent

[summarization_agent]
  Tools used (this turn): document_reader(doc_id="CON-001")
  Structured output schema: SummarizationResponse

  Response:
  Service Agreement Summary (CON-001):

  - Parties Involved:
    - Provider: DocDacity Solutions Inc.
    - Client: Healthcare Partners LLC

  - Services Provided:
    1. Document Processing Platform Access
    2. 24/7 Technical Support
    3. Monthly Data Analytics Reports
    4. Compliance Monitoring

  - Duration: 12 months

  - Costs:
    - Monthly Fee: $15,000
    - Total Contract Value: $180,000

  - Termination Clause: Either party may terminate with 60 days written notice.

[update_memory]
  Summary: Discussed invoice INV-001 details and summarized contract CON-001.
  Sources: ["INV-001", "CON-001"]

Actions taken: ['classify_intent', 'summarization_agent', 'update_memory']
```

### Example 3: Calculation Intent

```
User: Calculate the total amount of invoices INV-002 and INV-003 combined.

[classify_intent]
  Intent: calculation (confidence: 0.95)
  Reasoning: The user's request explicitly involves calculating the total amount
  of two invoices, which falls under the 'calculation' category. The intent is
  clear and unambiguous as it requires a mathematical operation to determine the
  combined total of the specified invoices.
  Next step: calculation_agent

[calculation_agent]
  Tools used (this turn):
    1. document_reader(doc_id="INV-002") -> Total Due: $69,300
    2. document_reader(doc_id="INV-003") -> Total Due: $214,500
    3. calculator(expression="69300 + 214500") -> "283800"
  Structured output schema: CalculationResponse

  Response:
  The total amount of invoices INV-002 and INV-003 combined is $283,800.

[update_memory]
  Summary: User requested the total of INV-002 ($69,300) and INV-003 ($214,500).
  Combined total: $283,800.
  Sources: ["INV-002", "INV-003"]

Actions taken: ['classify_intent', 'calculation_agent', 'update_memory']
```

### Runtime Artifacts Generated

After execution, the following directories are created:

```
logs/
  tool_usage_20260623_120624.json    # Complete history of all tool calls

sessions/
  e167ec2b-b9f4-449b-ab56-001d656e8c38.json  # Full session with messages,
                                              # token usage, tool calls, and
                                              # conversation state
```

The **logs/** directory records every tool invocation with timestamps, input parameters, and output results. The **sessions/** directory stores full conversation state including LLM messages with token usage metadata, tool call details, and accumulated actions across all turns.

### Per-Turn Tool Isolation

A key implementation detail: `tools_used` is scoped to the **current turn only**. The `invoke_react_agent` helper tracks the count of input messages and only extracts `ToolMessage` names from messages generated during the current invocation:

```python
input_count = len(messages)
result = agent.invoke({"messages": messages})
new_messages = result.get("messages", [])[input_count:]
tools_used = [m.name for m in new_messages if isinstance(m, ToolMessage)]
```

This ensures that turn 2's `tools_used` does not include tools from turn 1, even though the full message history is passed for context.
