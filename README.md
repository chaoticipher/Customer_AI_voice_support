# 🛍️ StyleShop AI Voice Customer Support Bot

An AI-powered **voice-enabled customer support system** for e-commerce platforms like Myntra/Flipkart.
This bot can handle **order tracking, returns, exchanges, refunds, and customer queries** using natural voice interaction.

---

## 🚀 Features

* 🎤 **Voice-enabled interaction (Speech-to-Text + Text-to-Speech)**
* 🤖 **AI-powered responses using OpenAI**
* 🔊 **AWS Polly for natural voice output**
* 🧠 **Context-aware conversation (remembers user & ticket details)**
* 📦 **Order Management**

  * Order Tracking
  * Return Requests
  * Exchange Requests
  * Refund Queries
* 🎫 **Ticket System**

  * Auto ticket generation (RE / RF / EX format)
  * Ticket status tracking
  * Ticket cancellation
* ⚡ **Smart Features**

  * Voice interruption (barge-in)
  * Low latency responses
  * No hallucination (strict DB-based answers)
* 🗄️ **MongoDB Atlas Integration**
* 💻 **Interactive UI with real-time updates**

---

## 🧠 Tech Stack

| Layer     | Technology Used                   |
| --------- | --------------------------------- |
| Frontend  | HTML, JavaScript (Web Speech API) |
| Backend   | FastAPI (Python)                  |
| AI Engine | OpenAI API                        |
| Voice     | AWS Polly                         |
| Database  | MongoDB Atlas                     |

---

## 📂 Project Structure

```
styleshop-bot/
│
├── backend/
│   ├── config/
│   ├── routes/
│   ├── services/
│   ├── models/
│   ├── utils/
│   └── main.py
│
├── frontend/
│   └── index.html
│
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/styleshop-bot.git
cd styleshop-bot
```

---

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4️⃣ Setup Environment Variables

Create `.env` file:

```env
OPENAI_API_KEY=your_openai_key
AWS_ACCESS_KEY=your_aws_key
AWS_SECRET_KEY=your_aws_secret
MONGO_URI=your_mongodb_uri
```

---

### 5️⃣ Run Backend

```bash
uvicorn backend.main:app --reload
```

---

### 6️⃣ Run Frontend

Open:

```
frontend/index.html
```

---

## 🧪 Example Use Cases

### 🎯 Return Flow

* User: "I want to return my product"
* Bot:

  * Asks name & order ID
  * Fetches order from DB
  * Checks return eligibility
  * Creates ticket → `RE1234`

---

### 🎯 Exchange Suggestion

* If reason = size issue
  → Bot suggests exchange instead of return

---

### 🎯 Ticket Tracking

* User: "Check my return status"
* Bot:

  * Asks ticket ID
  * Fetches data from DB
  * Responds with status

---

## 🔥 Advanced Capabilities

* 🧠 Context Memory (remembers previous conversation)
* 🎤 Voice Interruption (user can interrupt bot anytime)
* ⚡ Auto-recovery mic system (no freeze)
* 🔍 Smart product matching
* 🚫 No hallucination responses

---

## ⚠️ Security Note

* Do NOT push `.env` file
* Always rotate API keys if exposed
* Use `.env.example` for sharing configs

---

## 📸 Demo (Optional)

*Add screenshots or demo video here*

---

## 🤝 Contribution

Feel free to fork and improve this project.

---

## 👨‍💻 Author

**Siddhant Singh**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
