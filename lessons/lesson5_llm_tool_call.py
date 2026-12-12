import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from lesson4_adzuna_tool import search_jobs

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    temperature=0,
)
llm_with_tools = llm.bind_tools([search_jobs])

messages = [
    SystemMessage(
        content="You are a job market research assistant. "
        "Use the search_jobs tool to find real postings. "
        "Choose the arguments yourself."
    ),
    HumanMessage(content="Find recent postings for a data analyst in Bangalore."),
]

# 1. The model decides whether and how to call the tool
ai_msg = llm_with_tools.invoke(messages)
print("Model requested these tool calls:")
for call in ai_msg.tool_calls:
    print(" ", call["name"], call["args"])

# 2. Our code runs the tool and returns a short summary to the model
messages.append(ai_msg)
for call in ai_msg.tool_calls:
    result = search_jobs.invoke(call["args"])
    summary = f"total_count={result['total_count']}, returned={len(result['jobs'])}, error={result.get('error')}"
    print("Tool result:", summary)
    messages.append(ToolMessage(content=summary, tool_call_id=call["id"]))

# 3. The model writes its reply using the tool result
final = llm_with_tools.invoke(messages)
print("Model reply:", final.content)