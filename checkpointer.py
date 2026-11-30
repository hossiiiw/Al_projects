import dotenv
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.5
        )

        self.agent = create_agent(
            model=self.llm,
            system_prompt="Give a short answers",
            tools=[],
            checkpointer=InMemorySaver()
        )

    def chat(self):
        active_session = "session_1"
        while True:
            user_input = input(
                'Ask your question  ("q" to terminate , "ch" to change session) : ').strip().lower()

            if user_input == "q":
                break

            if user_input == "ch":
                active_session = "session_2" if active_session == "session_1" else "session_1"

                print("Done")
                continue

            config = {"configurable": {"thread_id": active_session}}
            response = self.agent.invoke(
                {"messages": HumanMessage(user_input)}, config)

            print(response["messages"][-1].content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
