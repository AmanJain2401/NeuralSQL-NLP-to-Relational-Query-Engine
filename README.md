# NeuralSQL
NeuralSQL is a RAG (Retrieval-Augmented Generation) application that allows users to chat with a MySQL database using natural language.  
Built with LangChain, Streamlit, and Ollama, it translates user questions into SQL queries, executes them, and provides human-friendly answers based on the database results.  

-----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Features
- **Natural Language to SQL:** Converts complex English questions into valid MySQL queries.  
- **Contextual Memory:** Remembers previous parts of the conversation to handle follow-up questions.  
- **Schema-Aware:** Automatically fetches the database schema to ensure high query accuracy.  
- **Local LLM Integration:** Uses Ollama to run models like Llama 3 or custom fine-tuned SQL models locally for data privacy.  
- **Interactive UI:**  A clean, sidebar-driven interface built with Streamlit.  
-----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Architecture
The application uses a two-stage LangChain process:    
- **SQL Generation Chain:** Takes the user's question and schema to write a raw SQL query.  
- **Response Synthesis Chain:** Takes the SQL result and the original question to draft a natural language response as a "Data Analyst."  
![Architecture](docs/Architecture.jpg)

-----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Installation and setup
1. Prerequisites  
    - Python 3.9+  
    - **MySQL Server:** Ensure you have a running instance (e.g., the Chinook sample database).  
    - **Ollama:** Installed and running locally.  
    - Pull the base model: ollama pull llama3    
    - (Optional) If using your fine-tuned model, ensure it is registered in Ollama as my-fine-tuned-sql.  

2. Installation
Clone the repository and install the dependencies:  

```Bash
git clone https://github.com/AmanJain2401/NeuralSQL-NLP-to-Relational-Query-Engine.git
cd NeuralSQL
pip install -r requirements.txt
```

3. Environment Setup
Create a .env file in the root directory (though the UI handles most inputs, this is good practice for LangChain):

```bash
# Example .env content
GROQ_API_KEY=your_key_if_using_groq
```
4. Running the App
```Bash
streamlit run app.py
```
-----------------------------------------------------------------------------------------------------------------------------------------------------------------
# Project Structure
```bash
NeuralSQL/  
├── src/  
│   ├── app.py             # Main Streamlit application & LangChain logic  
│   └── phi_download.py    # Script to download the Phi-3 base model  
├── data/                  # Local folder for database files or CSVs (Gitignored)  
├── sqlchat/               # Virtual environment or local project metadata (Gitignored)  
├── .env                   # Environment variables for API keys/DB credentials (Gitignored)  
├── .gitignore             # Specifies intentionally untracked files to ignore  
├── Modelfile              # Configuration for creating the Ollama model  
├── README.md              # Project documentation  
├── requirements.txt       # List of Python dependencies  
├── train_windows.py       # QLoRA fine-tuning script for the SQL adapter  
└── merge_script.py        # Script to merge LoRA adapters with the base model  
```
------------------------------------------------------------------------------------------------------------------------------------------------

**NOTE:** Before running app.py, make sure you have used phi_download.py to fetch the base weights and train_windows.py if you intend to use your custom fine-tuned SQL adapter.

-----------------------------------------------------------------------------------------------------------------------------------------------------------------
# License
This project is licensed under the MIT License - see the LICENSE file for details.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------