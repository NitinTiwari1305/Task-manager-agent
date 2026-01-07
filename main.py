from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from todoist_api_python.api import TodoistAPI
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

todoist_api_key = os.getenv("TODOIST_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

todoist = TodoistAPI(todoist_api_key)


class AddTaskInput(BaseModel):
    task: str = Field(description="The content of the task to add")
    desc: Optional[str] = Field(None, description="An optional description for the task")

@tool(args_schema=AddTaskInput)
def add_task(task, desc=None):
    """Add a new task to the user's task list.
    Use this when the user wants to add or create a task
    """
    todoist.add_task(content=task,
                     description=desc)


@tool
def show_tasks():
    """Show all tasks from Todoist.
    Use this tool when the user wants to see their tasks.
    """
    results_paginator = todoist.get_tasks()
    tasks = []
    for task_list in results_paginator:
        for task in task_list:
            tasks.append(task.content)
    return tasks


tools = [add_task, show_tasks]

llm = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key=gemini_api_key,
    temperature=0.3
)

system_prompt = """You are a helpful assistant.
You will help the user add tasks.
You will help the user show existing tasks. If the user asks to show the tasks: for example, "show me the tasks"
print out the tasks to the user. Print them in a bullet list format.
"""

# Create memory checkpointer for conversation history
checkpointer = MemorySaver()

# Create agent using langchain.agents.create_agent
agent = create_agent(
    llm,
    tools,
    system_prompt=system_prompt,
    checkpointer=checkpointer
)

# Configuration for conversation thread (for memory persistence)
config = {"configurable": {"thread_id": "task_manager_session"}}

while True:
    user_input = input("You: ")
    # Invoke agent with messages format
    response = agent.invoke(
        {"messages": [("user", user_input)]},
        config
    )
    # Get the last AI message from the response
    last_message = response["messages"][-1]
    print(last_message.content)