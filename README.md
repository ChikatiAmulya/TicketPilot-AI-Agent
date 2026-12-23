
# 🎫 TicketPilot – AI-Powered Support Ticket Triage Agent

## 📌 Project Overview

TicketPilot is an AI-powered customer support triage agent built using Python and Google's Gemini API.

It automatically analyzes customer support tickets, identifies their categories, determines priority levels, and uses Python tools to retrieve order information and check refund eligibility.

The agent generates professional customer replies and flags unresolved tickets for human review.

## 🎯 Problem Statement

Customer support teams receive large volumes of tickets every day. Manually analyzing, categorizing, and responding to every ticket can be time-consuming.

TicketPilot addresses this problem by automating ticket analysis and tool-based information retrieval using an AI agent.

## 🚀 Key Features

- Automatic ticket classification.
- High, Medium, and Low priority detection.
- Gemini-powered AI agent.
- Python function calling.
- Multi-round tool execution.
- Order status lookup.
- Refund eligibility verification.
- Automatic customer reply generation.
- Exception handling.
- Human review fallback.
- Maximum tool-call safety limit.
- JSON-based result storage.
- Streamlit analytics dashboard.
- CSV report export.

## 🛠️ Technologies Used

- Python
- Google Gemini API
- Google GenAI SDK
- Streamlit
- Pandas
- JSON
- Python Dotenv

## 🔧 Available Agent Tools

### 1. lookup_order_status()

Retrieves the current status of a customer's order.

### 2. classify_ticket_category()

Classifies tickets into:

- Billing
- Shipping
- Bug
- Other

### 3. check_refund_eligibility()

Checks whether an order is eligible for a refund.

## 🧠 Agent Workflow

1. Load customer support tickets.
2. Analyze ticket subject and description.
3. Detect ticket priority.
4. Send ticket information to Gemini.
5. Gemini selects the required Python tools.
6. Execute the requested tools.
7. Return tool results to Gemini.
8. Generate a professional customer reply.
9. Flag unresolved tickets for human review.
10. Save results in JSON format.

## 📂 Project Structure

TicketPilot/
│
├── main.py
├── tools.py
├── agent_prompt.txt
├── tickets.json
├── processed_tickets.json
├── dashboard.py
├── test_tool_correction.py
├── .env
├── requirements.txt
└── README.md

## ⚙️ Installation

### Step 1: Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### Step 2: Navigate to the project

cd First_AI_Agent

### Step 3: Install dependencies

pip install -r requirements.txt

### Step 4: Configure API Key

Create a .env file:

GEMINI_API_KEY=your_api_key_here

Never upload your actual API key to GitHub.

## ▶️ Running the Agent

Run:

python main.py

The agent processes tickets and saves the results in:

processed_tickets.json

## 🧪 Testing

### Safety Cap Test

python main.py --test-safety-cap

Verifies that the agent stops after five tool-call rounds and flags unresolved tickets.

### Manual Tool Correction Test

python test_tool_correction.py

Demonstrates correction of an incorrect tool decision.

## 📊 Running the Dashboard

Run:

streamlit run dashboard.py

The dashboard displays:

- Total tickets
- Priority distribution
- Ticket categories
- Human review count
- Individual ticket details
- CSV report download

## 🔐 Error Handling and Safety

- Handles API and ticket-processing failures.
- Prevents unlimited tool-calling loops.
- Uses human review for unresolved tickets.
- Avoids inventing order information.
- Checks refund eligibility before making refund claims.

## 🔮 Future Enhancements

- Automatic ticket assignment.
- Database integration.
- Real-time ticket monitoring.
- Email notification system.
- Advanced AI-based priority detection.
- Human support review interface.

## 👩‍💻 Developed By

Amulya Chikati

AI/ML Engineering Student

Project: TicketPilot – AI Support Ticket Triage Agent
