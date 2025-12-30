from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate # To create prompts for llm
from langchain_core.runnables import RunnablePassthrough
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser # To make sure chain retirns string
#from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_community.chat_models import ChatOllama
import streamlit as st

def init_database(user: str, password: str, host: str, port: str, database: str) -> SQLDatabase:
  db_uri = f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{database}"
  return SQLDatabase.from_uri(db_uri) # Wrapper around sql alchemy

def get_sql_chain(db): # Creating template for our prompt that will go to llm
    template = """
    You are a data analyst at a company. You are interacting with a user who is asking you questions about the company's database.
    Based on the table schema below, write a SQL query that would answer the user's question. Take the conversation history into account.
    
    <SCHEMA>{schema}</SCHEMA>
    
    Conversation History: {chat_history}
    
    Write only the SQL query and nothing else. Do not wrap the SQL query in any other text, not even backticks.
    
    For example:
    Question: which 3 artists have the most tracks?
    SQL Query: SELECT ArtistId, COUNT(*) as track_count FROM Track GROUP BY ArtistId ORDER BY track_count DESC LIMIT 3;
    Question: Name 10 artists
    SQL Query: SELECT Name FROM Artist LIMIT 10;
    
    Your turn:
    
    Question: {question}
    SQL Query:
    """
    propmpt = ChatPromptTemplate.from_template(template)

    
    """
    llm = ChatOllama(
        model="llama3:latest",      # The model I pulled
        temperature=0.0
    )
    """
    llm = ChatOllama(
     model="my-fine-tuned-sql", # Change this line!
     temperature=0.0
    )

    def get_schema(_): # Returns the schema of our database
        return db.get_table_info()
    
    return (
        RunnablePassthrough.assign(schema = get_schema)
        | propmpt
        | llm
        | StrOutputParser()
        )

# Putting sql chain inside full chain which takes sql query and runs through databases 
# and feed it to llm which gives response in natural lang
def get_response(user_query: str, db: SQLDatabase, chat_history: list):
    sql_chain = get_sql_chain(db)

    template = """
       you are a data analyst at a company. you are interacting with a user who is asking you questions about the company's Database.
       Based on the table schema below, sql query, and sql response, write a natural language response.

       <SCHEMA>{schema}</SCHEMA>
       Conversation History: {chat_history}
       SQL Query: <SQL>{query}</SQL>
       User Question: {question}
       SQL Response: {response}
    
    """

    prompt = ChatPromptTemplate.from_template(template)
    
    """
    llm = ChatOllama(
        model="llama3:latest",      # The model I pulled
        temperature=0.0
    )
    """
    llm = ChatOllama(
     model="my-fine-tuned-sql", # Change this line!
     temperature=0.0
    )

    Chain = (
        RunnablePassthrough.assign(query=sql_chain).assign(
            schema=lambda _:db.get_table_info(),
            response = lambda vars: db.run(vars["query"]),
            )
            | prompt
            | llm
            | StrOutputParser()
    )

    return Chain.invoke({
        "question": user_query,
        "chat_history": chat_history
    })

if "chat_history" not in st.session_state:
    st.session_state.chat_history =[ 
        AIMessage(content = "Hello!!! I am you SQL SmartBot, please query me about your interesting Databse.")
    ]

load_dotenv()

# Creating streamlit ui:
st.set_page_config(page_title="TaLktoData", page_icon=":speech_balloon:")

st.title("Talk To Data") # Title fot the ui page

# Creating subheader
with st.sidebar:
    st.subheader("Settings")
    st.write("This is a simple chat application using MySQL. Connect to the database and start chatting.")
    
    #Connecting text input to the sqlserver:
    st.text_input("Host", value="localhost", key="Host")
    st.text_input("Port", value="3306", key="Port")
    st.text_input("User", value="root", key="User")
    st.text_input("Password", type="password", value="admin", key="Password")
    st.text_input("Database", value="chinook", key="Database")
    
    if st.button("Connect"): # If button is True, ie, If one clicks the button -> connect to the sql DB
        with st.spinner("Connecting to database..."):
            # Describing session states
            db = init_database(
                st.session_state["User"],
                st.session_state["Password"],
                st.session_state["Host"],
                st.session_state["Port"],
                st.session_state["Database"]
            )
            st.session_state.db = db
            st.success("Connected to database!")


for message in st.session_state.chat_history:
    if isinstance(message, AIMessage):
        st.markdown(message.content) # MArkdown to display as list

    elif isinstance(message, HumanMessage):
        st.markdown(message.content)

# SQL Chain with history of conversation:
user_query = st.chat_input("Type a message.....") # Storing users message
if user_query is not None and user_query.strip() != "":

    st.session_state.chat_history.append(HumanMessage(content=user_query))

    with st.chat_message("Human"):
        st.markdown(user_query)
    
    with st.chat_message("AI"):
        response = get_response(user_query, st.session_state.db, st.session_state.chat_history)
        st.markdown(response)
    
    st.session_state.chat_history.append(AIMessage(content=response))