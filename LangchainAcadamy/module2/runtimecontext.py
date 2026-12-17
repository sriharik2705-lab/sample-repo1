from dataclasses import dataclass
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime

# 1. Define runtime context
@dataclass
class Context:
    user_name: str
    department: str
    role: str

# 2. Create a tool that accesses runtime context
@tool
def get_employee_details(runtime: ToolRuntime[Context]) -> str:
    """Get current employee details."""

    user = runtime.context

    return f"""
    Name: {user.user_name}
    Department: {user.department}
    Role: {user.role}
    """

# 3. Initialize Groq model
model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1,
    max_tokens=1024
)

# 4. Create agent
agent = create_agent(
    model=model,
    tools=[get_employee_details],
    context_schema=Context,
    system_prompt="You are an employee support assistant."
)

# 5. Invoke agent with runtime context
result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "Who am I and which department do I work in?"}
        ]
    },
    context=Context(
        user_name="Srihari",
        department="Automation",
        role="Technical Lead"
    )
)

print(result["messages"][-1].content)