# GitLab Assistant - RAG Chatbot

An interactive chatbot that uses Retrieval-Augmented Generation (RAG) to provide information from GitLab's Handbook and Direction pages

## Project Structure

- `RAG_backend/`: Python Flask server for data processing, vector storage, and AI inference.
- `RAG_frontend/`: React (Vite) frontend for the chat interface and document management.

## Prerequisites

- **Python**: 3.9 or higher
- **Node.js**: 18.x or higher
- **Google Gemini API Key**: Required for the LLM.

---

## Backend Setup

1. **Navigate to the backend directory**:
   ```powershell
   cd RAG_backend
   ```

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the `RAG_backend` directory (if not already present) and add your Gemini API Key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Run the Backend Server**:
   ```powershell
   python main.py
   ```
   The backend will start on `http://localhost:5000`.

---

## Frontend Setup

1. **Navigate to the frontend directory**:
   ```powershell
   cd RAG_frontend
   ```

2. **Install dependencies**:
   ```powershell
   npm install
   ```

3. **Run the Development Server**:
   ```powershell
   npm run dev
   ```
   The frontend will typically be available at `http://localhost:5173`.

---

## Usage Instructions

### 💬 Chatting
- Open the application in your browser.
- Type your questions about the GitLab Handbook or Direction in the chat input.
- The assistant will retrieve relevant excerpts and generate a professional response using Google Gemini.

### 📄 PDF Document Training
- You can upload PDF documents to supplement the knowledge base.
- The system will extract text, chunk it, and index it into the local FAISS vector database.

### 🔄 GitLab Sync
- The system can sync with GitLab's handbook repository.
- It uses a scraper to process markdown files from a local `handbook` folder or by cloning the repository as configured in `gitlab_scraper.py`.

## Key Technologies

- **Backend**: Flask, LangChain, FAISS, Google Generative AI (Gemini), HuggingFace Embeddings.
- **Frontend**: React, Vite, Axios, React Icons, TailwindCSS.
- **Data Processing**: PyPDF2, Datasets, Transformers, Cross-Encoders.
