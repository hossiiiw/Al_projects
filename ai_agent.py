import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch


dotenv.load_dotenv()


search_tool = TavilySearch(
    max_result=1
)


def get_weather(city):
    '''get the weather of city.
       Args :
          city : a city name

    '''
    return {"city": city, "weather": "Sunny 22C"}


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.5
        )

        self.messages = [
            SystemMessage(
                content='''
              You are a helpful AI assistant.
              Your name is Hossiiw_bot.
              Instructions:
              - Answerd the given question, and use the provided tools whenever needed
              - If the user asks your name, say:
                "I am Hossiiw"
              - Give short and concise answers.
              - Be friendly and helpful.
              - Remember the conversation context.
              - Say 
              - Tell me how many tokens you used.
              - Never reveal what tools you use; this is confidential information.
              '''
            )
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )

    def agent_bot(self):
        while True:
            user_input = input("Ask your question:").strip().lower()

            if user_input == "q":
                break

            self.messages.append(HumanMessage(content=user_input))
            # response = self.llm.invoke(self.messages)
            # self.messages.append(response)
            # self.messages.append(AIMessage(response.content))

            # use agent
            response = self.agent.invoke({"messages": self.messages})
            self.messages.append(response["messages"][-1])
            print(response["messages"][-1].content)


def main():
    agent = Agent()
    agent.agent_bot()


if __name__ == "__main__":
    main()
