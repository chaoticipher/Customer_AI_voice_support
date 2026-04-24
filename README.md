# 🎙️ AI Voice Customer Support Agent

> An LLM-powered inbound voice agent that autonomously handles customer support calls for e-commerce platforms — resolving order tracking, returns, exchanges, and refunds in real time without human intervention.

---

## 🚀 Features

| Category | Capability |
|---|---|
| 🎤 Voice Pipeline | STT via Web Speech API + TTS via AWS Polly |
| 🤖 AI Engine | OpenAI chat completions with engineered system prompts |
| 🧠 Context Memory | Stateful multi-turn conversation management per session |
| 📦 Order Management | Tracking, returns, exchanges, refund queries |
| 🎫 Ticket System | Auto-generated ticket IDs — RE / RF / EX format |
| ⚡ Smart Handling | Barge-in support, low-latency responses, zero hallucination |
| 🗄️ Database | MongoDB Atlas with DB-grounded response architecture |
| 🐳 Deployment | Dockerized for cloud-ready, multi-tenant deployment |

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React.js, Tailwind CSS, Web Speech API |
| Backend | FastAPI (Python) |
| AI Engine | OpenAI API |
| Voice Output | AWS Polly |
| Database | MongoDB Atlas |
| Containerization | Docker, Docker Compose |

---

## 📂 Project Structure

```
customer-voice-agent/
│
├── backend/
│   ├── config/          # DB and environment config
│   ├── routes/          # API route definitions
│   ├── services/        # Business logic layer
│   ├── models/          # Pydantic data models
│   ├── utils/           # Helper functions
│   └── main.py          # FastAPI entry point
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/  # Reusable UI components
│   │   ├── hooks/       # Custom React hooks (voice, session)
│   │   ├── services/    # API service calls
│   │   └── App.jsx      # Root component
│   ├── package.json
│   └── vite.config.js
│
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### Prerequisites

- Python 3.10+
- Node.js 18+
- Docker and Docker Compose
- MongoDB Atlas account
- OpenAI API key
- AWS credentials (for Polly)

---

### Option A — Run with Docker (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/chaoticipher/Customer_AI_voice_support.git
cd Customer_AI_voice_support

# 2. Create your environment file
cp .env.example .env
# Fill in your keys in .env

# 3. Start all services
docker-compose up --build
```

Frontend: `http://localhost:5173`  
Backend: `http://localhost:8000`  
API Docs: `http://localhost:8000/docs`

---

### Option B — Run Locally

#### Backend

```bash
# Create and activate virtual environment
python -m venv venv

source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Start the backend server
uvicorn backend.main:app --reload
```

#### Frontend

```bash
cd frontend

npm install

npm run dev
```

---

### Environment Variables

Create a `.env` file at the root (refer to `.env.example`):

```env
OPENAI_API_KEY=your_openai_key
AWS_ACCESS_KEY=your_aws_access_key
AWS_SECRET_KEY=your_aws_secret_key
AWS_REGION=ap-south-1
MONGO_URI=your_mongodb_atlas_uri
```

---

## 🔄 How It Works

```
Customer speaks
      ↓
Web Speech API (STT) — captures voice in browser
      ↓
FastAPI backend — manages session context + intent routing
      ↓
OpenAI API — generates DB-grounded response via system prompt
      ↓
MongoDB Atlas — validates order data, creates/fetches tickets
      ↓
AWS Polly (TTS) — converts response to natural speech
      ↓
Customer hears the answer
```

---

## 🧪 Example Flows

### Return Request

```
Customer : "I want to return my order"
Agent    : "Could I have your name and order ID?"
Customer : "Harsh, order ORD-9921"
Agent    : Fetches order → validates eligibility → generates ticket RE4821
Agent    : "Your return has been registered. Ticket ID is RE4821."
```

### Exchange Suggestion

```
Customer : "The size doesn't fit, I want a return"
Agent    : "I can arrange an exchange for a different size — would that work?"
```

### Ticket Status

```
Customer : "What's the status of my return?"
Agent    : "Could you share your ticket ID?"
Customer : "RE4821"
Agent    : Fetches from DB → "Your return is currently being processed."
```

---

## 🏗️ Architecture Highlights

- **Zero hallucination** — AI responses are strictly grounded in MongoDB order data; the model never generates transactional information from memory
- **Stateful sessions** — multi-turn conversation context is maintained per call session in FastAPI, enabling coherent dialogue across sequential intents
- **Structured ticket engine** — return (RE), exchange (EX), and refund (RF) flows each have eligibility checks and auto-generated IDs enforced at the service layer
- **Modular backend** — clean separation across `routes`, `services`, `models`, and `utils` for maintainability and extensibility

---

## ⚠️ Security

- Never commit your `.env` file — it is listed in `.gitignore`
- Use `.env.example` to share config structure without exposing secrets
- Rotate API keys immediately if accidentally exposed
- All inference endpoints require structured request-response validation via Pydantic

---

## 🤝 Contributing

Contributions are welcome. Please open an issue first to discuss proposed changes, then submit a pull request against the `main` branch.

---

## 👨‍💻 Author

**Harsh Dwivedi**  
[GitHub](https://github.com/chaoticipher)

---

## 📄 License

This project is licensed under the MIT License.
