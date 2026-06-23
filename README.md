# Document Assistant Project

An AI-powered document assistant built with LangChain and LangGraph. The assistant classifies user intent, routes each request to a specialized agent, retrieves document content, answers questions, summarizes documents, performs calculations, and maintains conversational memory across turns.

## Getting Started

These instructions set up the project locally from the `starter` directory and run the assistant from the command line.

### Dependencies

```
Python 3.10+
OpenAI-compatible API key
langchain>=0.2.0
langgraph>=0.6.7
langchain-openai>=0.1.0
langchain-core>=0.2.0
pydantic>=2.0.0
python-dotenv>=1.0.0
openai>=1.0.0
print-color>=0.4.6
```

### Installation

1. Create and activate a virtual environment.

```
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```
pip install -r requirements.txt
```

3. Configure environment variables.

```
cp .env.example .env
```

4. Add your API key to `.env`.

```
OPENAI_API_KEY=your_api_key_here
```

5. Run the assistant.

```
python3 main.py
```

## Testing

Run a syntax check across the implementation files.

```
python3 -m py_compile src/schemas.py src/prompts.py src/tools.py src/agent.py src/assistant.py main.py
```

Run the assistant and test representative user messages for each route.

```
python3 main.py
```

### Break Down Tests

The syntax check confirms that all Python modules compile successfully.

```
python3 -m py_compile src/schemas.py src/prompts.py src/tools.py src/agent.py src/assistant.py main.py
```

Intent routing can be tested with example prompts:

```
What is the total amount on invoice INV-001?
Summarize contract CON-001.
What is the difference between the highest and lowest invoice amounts?
```

Expected behavior:

- Q&A requests route to `qa_agent`.
- Summary requests route to `summarization_agent`.
- Calculation requests route to `calculation_agent` and use the calculator tool.
- Each turn then routes through `update_memory` before ending.

## Project Instructions

This project implements a multi-agent document assistant with the following deliverables.

### Schema Implementation

`AnswerResponse` and `UserIntent` are implemented in `src/schemas.py` using Pydantic.

`AnswerResponse` includes:

- `question`
- `answer`
- `sources`
- `confidence`
- `timestamp`

`UserIntent` includes:

- `intent_type`
- `confidence`
- `reasoning`

Validation is enforced with `Literal` intent values and confidence bounds between `0` and `1`.

### Workflow Creation and Routing

`src/agent.py` defines the LangGraph workflow:

```
classify_intent -> qa_agent | summarization_agent | calculation_agent -> update_memory -> END
```

The workflow uses:

- `StateGraph` for state orchestration
- conditional routing from `classify_intent`
- specialized agent nodes for Q&A, summarization, and calculations
- `update_memory` for summary and active document tracking
- `InMemorySaver` as the LangGraph checkpointer

The `actions_taken` field uses an `operator.add` reducer so each executed node is accumulated in order.

### Intent Classification

`classify_intent` uses `llm.with_structured_output(UserIntent)` and the prompt from `get_intent_classification_prompt()` to classify user input as:

- `qa`
- `summarization`
- `calculation`
- `unknown`

The classified intent determines the next graph node. Unknown intents default to the Q&A route.

### Agent Nodes

The assistant includes three specialized agent nodes:

- `qa_agent` answers document-specific questions with `AnswerResponse`.
- `summarization_agent` summarizes documents with `SummarizationResponse`.
- `calculation_agent` calculates document-based values with `CalculationResponse`.

Each node builds a prompt with `get_chat_prompt_template()`, invokes a ReAct agent with available tools, records tools used, stores the current response, and routes to memory update.

### Prompt Engineering

`src/prompts.py` selects the appropriate system prompt for each intent type:

- `QA_SYSTEM_PROMPT`
- `SUMMARIZATION_SYSTEM_PROMPT`
- `CALCULATION_SYSTEM_PROMPT`

The calculation prompt instructs the model to retrieve relevant documents, determine the mathematical expression, and use the calculator tool for every calculation.

### Tool Implementation

`create_calculator_tool` in `src/tools.py` is implemented with the LangChain `@tool` decorator.

The calculator tool:

- accepts a mathematical expression string
- validates characters and operators for safety
- evaluates basic math with `eval()` using disabled builtins
- logs usage through `ToolLogger`
- returns string results
- returns clear error messages for invalid expressions

The assistant also includes document search, document reader, and document statistics tools.

### State and Memory Persistence

`DocumentAssistant.process_message()` passes workflow configuration values through LangGraph configurable state:

- `thread_id` is set to the active session ID
- `llm` is set to the configured ChatOpenAI instance
- `tools` is set to the available tool list

The workflow is compiled with `InMemorySaver`, allowing LangGraph state to persist by thread ID. Session files are also saved under `sessions/`, and tool usage is logged under `logs/`.

### Example Conversations

Q&A example:

```
User: What documents mention patient claims?
Assistant: Searches relevant documents, reads matches, and answers with cited document IDs.
```

Summarization example:

```
User: Summarize invoice INV-001.
Assistant: Reads the invoice and returns a structured summary with key points and document IDs.
```

Calculation example:

```
User: What is the total of the two largest invoices?
Assistant: Searches invoice amounts, reads relevant documents, calls the calculator tool, and explains the result.
```

## Built With

* [LangChain](https://www.langchain.com/) - LLM application framework and tool abstractions
* [LangGraph](https://www.langchain.com/langgraph) - Stateful graph orchestration and checkpointer support
* [Pydantic](https://docs.pydantic.dev/) - Structured output schemas and validation
* [OpenAI Python SDK](https://github.com/openai/openai-python) - OpenAI-compatible model access
* [python-dotenv](https://pypi.org/project/python-dotenv/) - Environment variable loading

## License

[License](../LICENSE.md)
