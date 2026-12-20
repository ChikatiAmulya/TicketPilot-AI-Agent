# 🤖 First AI Agent – Gemini Function Calling

## 📌 Project Overview

First AI Agent is a Python-based AI agent developed using Google's Gemini API and Function Calling.

The agent understands user queries about order status, identifies when it needs external information, calls a Python function to retrieve order details, and sends the tool result back to Gemini to generate a final response.

This project demonstrates how AI agents can interact with external Python functions to perform real-world tasks instead of simply generating text.

## 🎯 Project Objectives

- Understand the fundamentals of AI agents.
- Learn how to integrate Google's Gemini API with Python.
- Implement Function Calling using the Gemini API.
- Connect AI models with custom Python functions.
- Retrieve order information based on user queries.

## ✨ Key Features

- **AI-Powered Interaction:** Uses Gemini to understand natural language queries.
- **Function Calling:** Gemini automatically decides when to call the Python order lookup function.
- **Order Status Tracking:** Retrieves order details using unique order IDs.
- **Python Tool Integration:** Executes custom Python functions based on AI-generated tool calls.
- **Final AI Response:** Sends the retrieved information back to Gemini for a user-friendly response.
- **Environment Variable Security:** Loads the Gemini API key using a `.env` file.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Gemini API | AI model integration |
| Google Gen AI SDK | Communication with Gemini |
| Function Calling | Connecting AI with Python tools |
| python-dotenv | Managing environment variables |

## 🧠 How the AI Agent Works

The project follows these steps:

1. **User Input:** The user asks about an order.
2. **AI Processing:** Gemini understands the query.
3. **Function Calling:** Gemini decides whether to call `lookup_order_status()`.
4. **Tool Execution:** Python executes the function and retrieves the order status.
5. **Tool Response:** The result is sent back to Gemini.
6. **Final Response:** Gemini generates a response using the retrieved information.

## 🔄 Project Workflow

```text
        User Query
             |
             v
       Gemini AI Model
             |
             v
      Function Calling
             |
             v
    lookup_order_status()
             |
             v
       Order Database
             |
             v
       Tool Result
             |
             v
       Gemini AI Model
             |
             v
       Final AI Response
```

## 📦 Sample Order Database

The project currently uses a sample Python dictionary as its order database.

| Order ID | Order Status |
|---|---|
| A123 | Shipped |
| A124 | Processing |
| A125 | Delivered |
| A126 | Cancelled |
| A127 | Out for delivery |
| A128 | Pending |

If an order ID does not exist, the function returns `not found`.

## 📂 Project Structure

```text
First_AI_Agent/
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd First_AI_Agent
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API Key

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never upload your actual API key to GitHub.

### 6. Run the Application

```bash
python main.py
```

## 📋 Requirements

The project uses the following Python libraries:

```text
google-genai
python-dotenv
```

Install them using:

```bash
pip install -r requirements.txt
```

## 💻 Sample Execution

**User Input:**

```text
What is the status of my order A123?
```

**Expected Tool Result:**

```text
{
    'order_id': 'A123',
    'status': 'Shipped'
}
```

**Expected Final AI Response:**

```text
Your order A123 has been shipped!
```

*Note: The exact wording of Gemini's response may vary.*

## 🔐 Security

- API credentials are stored in environment variables.
- The `.env` file should not be committed to GitHub.
- Add `.env` and `venv/` to `.gitignore`.
- Avoid printing or sharing API keys.

## 🚀 Future Enhancements

- Integrate a real-time order database.
- Add support for multiple user queries in a continuous chat loop.
- Implement conversation