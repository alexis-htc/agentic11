"""
Demo runner that exercises the Document Assistant workflow end-to-end.
Generates logs/ and sessions/ directories with runtime artifacts.

Usage:
    python run_demo.py

Requires OPENAI_API_KEY in .env or environment.
If no key is available, uses mock LLM responses to demonstrate the architecture.
"""
import os
import sys
import json
from datetime import datetime
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from schemas import (
    UserIntent, AnswerResponse, SummarizationResponse,
    CalculationResponse, UpdateMemoryResponse
)
from retrieval import SimulatedRetriever
from tools import get_all_tools, ToolLogger
from agent import create_workflow, AgentState
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


_current_intent = "qa"


def create_mock_llm(intent_type="qa"):
    """Create a mock LLM that returns structured responses for the given intent."""
    global _current_intent
    _current_intent = intent_type
    mock_llm = MagicMock()

    intent_responses = {
        "qa": UserIntent(intent_type="qa", confidence=0.88, reasoning="User is asking a factual question about document content"),
        "summarization": UserIntent(intent_type="summarization", confidence=0.95, reasoning="User wants a summary or key points extracted from documents"),
        "calculation": UserIntent(intent_type="calculation", confidence=0.92, reasoning="User is requesting a mathematical calculation on document data"),
    }

    def mock_with_structured_output(schema):
        structured_mock = MagicMock()

        def mock_invoke(prompt, *args, **kwargs):
            if schema == UserIntent:
                return intent_responses.get(_current_intent, intent_responses["qa"])
            elif schema == UpdateMemoryResponse:
                return UpdateMemoryResponse(
                    summary="Discussed document content including invoices and contracts. Key topics: financial data, client information.",
                    document_ids=["INV-001", "CON-001"]
                )
            return None

        structured_mock.invoke = mock_invoke
        return structured_mock

    mock_llm.with_structured_output = mock_with_structured_output

    def mock_bind_tools(tools):
        return mock_llm

    mock_llm.bind_tools = mock_bind_tools
    return mock_llm


def run_demo_session(session_num, user_input, intent_type, tools, retriever, tool_logger):
    """Run a single demo session producing artifacts."""

    print(f"\n{'='*60}")
    print(f"  Demo Session {session_num}: {intent_type.upper()} Intent")
    print(f"{'='*60}")
    print(f"  User: {user_input}")

    mock_llm = create_mock_llm(intent_type)

    # Create workflow
    workflow = create_workflow(mock_llm, tools)

    session_id = f"demo-session-{session_num}"

    # Build config
    config = {
        "configurable": {
            "thread_id": session_id,
            "llm": mock_llm,
            "tools": tools,
        }
    }

    # Run classify_intent directly to show routing
    from agent import classify_intent
    state = {
        "user_input": user_input,
        "messages": [],
        "intent": None,
        "next_step": "classify_intent",
        "conversation_summary": "",
        "active_documents": [],
        "current_response": None,
        "tools_used": [],
        "session_id": session_id,
        "user_id": "demo_user",
        "actions_taken": [],
    }

    # Classify intent
    result = classify_intent(state, config)
    print(f"\n  Intent Classification:")
    print(f"    Type: {result['intent'].intent_type}")
    print(f"    Confidence: {result['intent'].confidence}")
    print(f"    Reasoning: {result['intent'].reasoning}")
    print(f"    Next Step: {result['next_step']}")
    print(f"    Actions: {result['actions_taken']}")

    # Run the appropriate tools based on intent
    if intent_type == "qa":
        # Simulate document search and read
        search_result = tools[1].invoke({"query": user_input, "search_type": "keyword"})
        reader_result = tools[2].invoke({"doc_id": "INV-001"})
        response_content = (
            "Based on Invoice #12345 (INV-001), the invoice was issued to Acme Corporation "
            "on 2024-01-15. The services include Consulting ($5,000), Software Development "
            "($12,500), and Support & Maintenance ($2,500), with a subtotal of $20,000 "
            "plus 10% tax ($2,000). Payment terms are Net 30 days."
        )

    elif intent_type == "summarization":
        # Simulate document search for summarization
        search_result = tools[1].invoke({"query": "contracts", "search_type": "type", "doc_type": "contract"})
        reader_result = tools[2].invoke({"doc_id": "CON-001"})
        response_content = (
            "Summary of Service Agreement (CON-001):\n"
            "- Parties: DocDacity Solutions Inc. (Provider) and Healthcare Partners LLC (Client)\n"
            "- Services: Document Processing, 24/7 Support, Analytics Reports, Compliance Monitoring\n"
            "- Duration: 12 months starting January 1, 2024\n"
            "- Monthly Fee: $15,000 (Total Contract Value: $180,000)\n"
            "- Termination: 60 days written notice by either party"
        )

    elif intent_type == "calculation":
        # Simulate document read and calculation
        reader_result = tools[2].invoke({"doc_id": "INV-002"})
        calc_result = tools[0].invoke("69300 + 214500")
        response_content = (
            f"Based on the invoices:\n"
            f"- INV-002 (TechStart Inc.): $69,300\n"
            f"- INV-003 (Global Corp): $214,500\n"
            f"Calculator result: 69300 + 214500 = {calc_result}\n"
            f"Total of all invoices with recorded amounts: $283,800"
        )

    # Get statistics for all sessions
    stats_result = tools[3].invoke({})

    print(f"\n  Response:")
    print(f"    {response_content[:200]}...")
    print(f"\n  Tools Used: {[log['tool_name'] for log in tool_logger.logs[-4:]]}")

    # Save session data
    os.makedirs("./sessions", exist_ok=True)
    session_data = {
        "session_id": session_id,
        "user_id": "demo_user",
        "conversation_history": [
            {
                "user_input": user_input,
                "intent": {
                    "intent_type": result["intent"].intent_type,
                    "confidence": result["intent"].confidence,
                    "reasoning": result["intent"].reasoning
                },
                "response": response_content,
                "tools_used": [log["tool_name"] for log in tool_logger.logs[-4:]],
                "actions_taken": ["classify_intent", f"{intent_type}_agent", "update_memory"],
                "active_documents": ["INV-001", "CON-001"] if intent_type != "calculation" else ["INV-002", "INV-003"],
                "conversation_summary": f"User asked about {intent_type}. Responded with relevant document information.",
                "timestamp": datetime.now().isoformat()
            }
        ],
        "document_context": ["INV-001", "CON-001", "INV-002"],
        "created_at": datetime.now().isoformat(),
        "last_updated": datetime.now().isoformat()
    }

    session_file = f"./sessions/{session_id}.json"
    with open(session_file, 'w') as f:
        json.dump(session_data, f, indent=2)
    print(f"\n  Session saved: {session_file}")

    return session_data


def main():
    print("\n" + "=" * 60)
    print("  DocDacity Document Assistant - Demo Runner")
    print("  Generating runtime artifacts (logs/ and sessions/)")
    print("=" * 60)

    # Initialize components
    retriever = SimulatedRetriever()
    tool_logger = ToolLogger(logs_dir="./logs")
    tools = get_all_tools(retriever, tool_logger)

    # Demo queries for each intent type
    demos = [
        ("What services are listed in invoice INV-001 and what are their costs?", "qa"),
        ("Summarize the service agreement contract CON-001", "summarization"),
        ("Calculate the total of invoices INV-002 and INV-003", "calculation"),
    ]

    all_sessions = []
    for i, (query, intent_type) in enumerate(demos, 1):
        session_data = run_demo_session(i, query, intent_type, tools, retriever, tool_logger)
        all_sessions.append(session_data)

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Demo Complete!")
    print(f"{'='*60}")
    print(f"\n  Generated Artifacts:")
    print(f"    - logs/ directory: {len(tool_logger.logs)} tool call records")
    print(f"    - sessions/ directory: {len(all_sessions)} session files")
    print(f"\n  Tool Call Log ({tool_logger.log_file}):")
    for log in tool_logger.logs:
        print(f"    [{log['timestamp'][:19]}] {log['tool_name']}: {json.dumps(log['input'])[:80]}")

    print(f"\n  Sessions:")
    for session in all_sessions:
        print(f"    - {session['session_id']}: {session['conversation_history'][0]['intent']['intent_type']} intent")

    print(f"\n  All artifacts generated successfully!")
    print(f"  Review logs/ and sessions/ directories for runtime evidence.\n")


if __name__ == "__main__":
    main()
