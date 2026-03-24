from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Request body structure
class ChatRequest(BaseModel):
    message: str

# Tools
@tool
def calculator(a: float, b: float) -> str:
    """Add two numbers and return the result"""
    return f"The sum of {a} and {b} is {a + b}"

@tool
def say_hello(name: str) -> str:
    """Greet the user by name"""
    return f"Hello {name}, I hope you are well today"

# Initialize agent once
model = ChatOpenAI(temperature=0)
tools = [calculator, say_hello]
agent_executor = create_react_agent(model, tools)

# API endpoint
@app.post("/chat")
def chat(req: ChatRequest):
    user_input = req.message

    response_text = ""

    try:
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    content = getattr(message, "content", "")
                    
                    if content and isinstance(content, str):
                        response_text += content

        if not response_text:
            response_text = "No response generated."

        return {"response": response_text}

    except Exception as e:
        return {"response": f"Error: {str(e)}"}