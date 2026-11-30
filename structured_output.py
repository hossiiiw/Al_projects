import dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field

dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description="The name of user")
    age: int = Field(description="The age of user")
    companies: list[str] = Field(
        description="the companies associated with the user")
    net_worth: str = Field(
        description="the net worth of the user")


class Agent:

    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1
        )

    def chat(self):
        strucured_llm = self.llm.with_structured_output(
            User, method="json_schema")
        response = strucured_llm.invoke("Elon Reeve Musk [ˈiːlɒn ˈɹiːv ˈmʌsk] (* 28. Juni 1971 in Pretoria, Südafrika) ist ein südafrikanisch-kanadisch-US-amerikanischer Unternehmer. Er wurde als Gründer und technischer Leiter des PayPal-Vorgängers X.com und des Raumfahrtunternehmens SpaceX sowie als Leiter und Mitinhaber des Elektroautoherstellers Tesla bekannt. Darüber hinaus gründete er weitere Unternehmen und hält seit 2022 eine Mehrheitsbeteiligung an dem Mikrobloggingdienst X (vormals Twitter).")

        print(response)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
