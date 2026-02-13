
import langchain
import langchain.agents
print(f"LangChain version: {langchain.__version__}")
print("dir(langchain.agents):")
print(dir(langchain.agents))
try:
    from langchain.agents import AgentExecutor
    print("SUCCESS: Imported AgentExecutor from langchain.agents")
except ImportError:
    print("FAILURE: Could not import AgentExecutor from langchain.agents")

try:
    from langchain.agents.agent import AgentExecutor
    print("SUCCESS: Imported AgentExecutor from langchain.agents.agent")
except ImportError:
    print("FAILURE: Could not import AgentExecutor from langchain.agents.agent")
