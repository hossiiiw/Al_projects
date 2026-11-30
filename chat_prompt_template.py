import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


dotenv.load_dotenv()


class Agent:

    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1
        )

    def chat(self):
        history = [
            HumanMessage("I am tired"),
            AIMessage("----من خسته ام----"),
            HumanMessage("I love you"),
            AIMessage("----من عاشقتم----")
        ]

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are translator from {origin} to {to}"),
            MessagesPlaceholder(variable_name="history_list"),
            ("human", "{input}")
        ])

        # print(prompt.format_messages(origin="English" , to="Persian" , input="I love you"))

        chain = prompt | self.llm

        response = chain.invoke({
            "history_list": history,
            "origin": "English",
            "to": "Persian",
            "input": "Im am student"
        })

        print(response.content)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
