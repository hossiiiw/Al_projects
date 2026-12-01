import dotenv
import os
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain.agents import create_agent
# from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langchain.agents.middleware import SummarizationMiddleware
dotenv.load_dotenv()


class Agent:
    def __init__(self, checkpointer):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.5
        )

        self.agent = create_agent(
            model=self.llm,
            system_prompt="Give a short answers",
            tools=[],
            # checkpointer=InMemorySaver()
            checkpointer=checkpointer,
            middleware=[
                SummarizationMiddleware(
                    model=self.llm,
                    trigger=("tokens", 1000),
                    keep=("messages", 2)
                )
            ]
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

        config = {"configurable": {"thread_id": active_session}}
        state = self.agent.get_state(config)
        # print(state.values["messages"])
        for m in state.values["messages"]:
            print(
                type(m).__name__,
                m.content
            )


def main():

    db_url = os.environ["DATABASE_URL"]

    with PostgresSaver.from_conn_string(db_url) as checkpointer:
        checkpointer.setup()
        agent = Agent(checkpointer)
        agent.chat()


if __name__ == "__main__":
    main()
