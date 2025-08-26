# Time Series AI Agent 🚀

> **Transform your time series data into machine learning-ready datasets through intelligent, conversational AI interactions**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.0+-orange.svg)](https://langchain.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🌟 Overview

The Time Series AI Agent is an intelligent, no-code solution that revolutionizes how you prepare time series data for forecasting. Using advanced AI and natural language processing, it transforms complex data preprocessing into simple, conversational interactions.

**Key Benefits:**
- 🎯 **Zero Learning Curve** - Just chat with the AI like talking to a data scientist
- 🚀 **10x Faster** - Automated preprocessing that would take hours manually
- 🧠 **AI-Powered Insights** - Intelligent suggestions based on your data and goals
- 📊 **Real-time Pipeline** - Watch your data transform step-by-step
- 🔄 **Conversational Memory** - The AI remembers your preferences and context

## ✨ Features

### 🤖 **Intelligent AI Agent**
- **Advanced LangChain Integration** - Latest version with conversation memory
- **Context-Aware Conversations** - Remembers your dataset and preferences
- **Proactive Analysis** - Automatically detects issues and suggests improvements
- **Natural Language Understanding** - Chat naturally about your data goals

### 💬 **Conversational Interface**
- **Multi-turn Dialogues** - Ask questions, get clarifications, iterate naturally
- **Smart Suggestions** - AI recommends next steps based on your data
- **Interactive Workflow** - Click suggestions or chat your way through
- **Real-time Feedback** - See changes as they happen

### 🛠️ **Data Processing Tools**
- **Missing Value Handling** - Forward fill, interpolation, or removal
- **Categorical Encoding** - One-hot encoding for text columns
- **Feature Scaling** - Standardization and normalization
- **Time Series Features** - Lag features, rolling statistics, temporal patterns
- **Data Validation** - Automatic quality checks and recommendations

### 📊 **Visualization & Export**
- **Live Dataset Preview** - See your data transform in real-time
- **Pipeline Logging** - Complete audit trail of all transformations
- **Export Ready** - Download ML-ready datasets with documentation
- **Progress Tracking** - Visual indicators of completion status

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   FastAPI       │    │   AI Agent      │
│   (HTML/CSS/JS) │◄──►│   Backend       │◄──►│   (LangChain)   │
│                 │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   User Upload   │    │   Data          │    │   OpenAI        │
│   (CSV/Excel)   │    │   Processing    │    │   GPT-4         │
│                 │    │   (Pandas)      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- OpenAI API key
- Git

### 1. Clone & Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/time-series-ai-agent.git
cd time-series-ai-agent

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Set your OpenAI API key
# Windows
set OPENAI_API_KEY=your_api_key_here

# macOS/Linux
export OPENAI_API_KEY=your_api_key_here

# Or create a .env file
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

### 3. Run the Application

```bash
# Start the server
python main.py

# Or use the provided script
# Windows
start.bat

# The application will be available at http://localhost:8000
```

## 📖 Usage Guide

### 1. **Upload Your Dataset**
- Drag & drop your CSV or Excel file
- The AI automatically analyzes your data structure
- Get instant insights about data quality and preprocessing needs

### 2. **Chat with the AI**
The AI will guide you through the entire process:

```
AI: "I've analyzed your sales dataset and found some interesting patterns! 
     I notice you have missing values in the revenue column and categorical 
     data in the region column. What's your goal for this dataset?"

You: "I want to forecast sales for the next quarter"

AI: "Perfect! For time series forecasting, I'll need to:
     1. Handle the missing revenue values
     2. Encode the region column for modeling
     3. Create lag features for revenue
     4. Scale the numeric columns
     
     Let me start with the missing values. I'll use forward fill since 
     this is time series data. Is that okay?"
```

### 3. **Interactive Workflow**
- **Click Suggestions** - Use the AI's recommended next steps
- **Chat Naturally** - Ask questions, request changes, get explanations
- **Real-time Updates** - Watch your data transform as you chat
- **Pipeline Tracking** - See exactly what changes have been made

### 4. **Export & Deploy**
- Download your ML-ready dataset
- Get complete pipeline documentation
- Ready for model training in your preferred framework

## 🔧 Available Tools

| Tool | Description | Use Case |
|------|-------------|----------|
| `analyze_dataset` | Comprehensive data analysis with insights | Initial dataset exploration |
| `handle_missing_values` | Fill or remove missing data | Data quality improvement |
| `encode_categorical` | Convert text to numeric format | Feature preparation |
| `scale_numeric` | Normalize numeric features | Model performance |
| `create_lag_features` | Time-based feature engineering | Temporal dependencies |
| `generate_rolling_features` | Moving averages and statistics | Trend analysis |
| `create_time_features` | Extract temporal patterns | Seasonality detection |
| `resample_timeseries` | Standardize time intervals | Frequency alignment |

## 🎯 Example Workflows

### **Sales Forecasting**
1. Upload sales dataset with date, region, product, and revenue columns
2. AI detects missing values and suggests forward fill
3. Encode region and product categories
4. Create 7, 14, and 30-day lag features
5. Generate rolling averages for trend analysis
6. Scale numeric features for model training
7. Export ready dataset for Prophet, ARIMA, or LSTM models

### **Demand Prediction**
1. Upload demand data with timestamps and multiple variables
2. AI identifies seasonal patterns and suggests time features
3. Handle missing values with interpolation
4. Create interaction features between variables
5. Scale and normalize all features
6. Ready for advanced forecasting models

## 🛠️ Tech Stack

### **Backend**
- **FastAPI** - Modern, fast web framework for building APIs
- **LangChain 0.1.0** - Latest version for AI agent capabilities
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Pydantic** - Data validation and settings management

### **Frontend**
- **HTML5/CSS3** - Modern, responsive design
- **JavaScript (ES6+)** - Interactive user experience
- **Bootstrap 5** - Professional UI components
- **Chart.js** - Data visualization (planned)

### **AI & ML**
- **OpenAI GPT-4** - Advanced language model for natural conversations
- **Function Calling** - Precise tool execution based on user intent
- **Conversation Memory** - Context retention across interactions

### **Data Processing**
- **Pandas** - Data manipulation and analysis
- **Scikit-learn** - Machine learning preprocessing
- **NumPy** - Numerical operations and array handling

## 📁 Project Structure

```
time-series-ai-agent/
├── main.py                 # FastAPI application with AI agent
├── templates/
│   └── index.html         # Main application interface
├── requirements.txt        # Python dependencies
├── README.md              # This documentation
├── sample_data.csv        # Example dataset for testing
├── start.bat              # Windows startup script
├── .gitignore             # Git ignore patterns
└── venv/                  # Virtual environment
```

## 🔌 API Reference

### **Core Endpoints**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application interface |
| `/upload` | POST | Upload and analyze dataset |
| `/chat` | POST | Interact with AI agent |
| `/export` | GET | Download processed dataset |
| `/dataset-info` | GET | Get current dataset metadata |
| `/pipeline-log` | GET | View transformation history |

### **Data Models**

```python
class PreprocessingRequest(BaseModel):
    user_message: str
    conversation_history: Optional[List[Dict]] = None

class PreprocessingResponse(BaseModel):
    response: str
    dataset_preview: Optional[Dict] = None
    pipeline_log: List[Dict] = None
    suggestions: Optional[List[str]] = None
```

## 🚧 Current Limitations

- Single dataset processing at a time
- Basic preprocessing operations (expandable)
- OpenAI API dependency
- No persistent storage between sessions

## 🔮 Roadmap

### **Short Term (1-2 months)**
- [ ] Advanced feature engineering (seasonality, trend decomposition)
- [ ] Multiple dataset support
- [ ] Custom preprocessing functions
- [ ] Enhanced visualization tools

### **Medium Term (3-6 months)**
- [ ] Model training integration
- [ ] Pipeline versioning and rollback
- [ ] Cloud deployment options
- [ ] API rate limiting and caching

### **Long Term (6+ months)**
- [ ] Multi-user support
- [ ] Advanced ML model integration
- [ ] Real-time data streaming
- [ ] Enterprise features

## 🤝 Contributing

We welcome contributions! Here's how you can help:

### **Getting Started**
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes
4. Add tests if applicable
5. Commit your changes: `git commit -m 'Add amazing feature'`
6. Push to the branch: `git push origin feature/amazing-feature`
7. Open a Pull Request

### **Development Setup**
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Run linting
flake8 main.py
black main.py
```

### **Code Style**
- Follow PEP 8 guidelines
- Use type hints where possible
- Add docstrings to functions
- Write clear commit messages

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support & Community

### **Getting Help**
- 📖 **Documentation** - This README and inline code comments
- 🐛 **Issues** - Report bugs or request features on GitHub
- 💬 **Discussions** - Ask questions and share ideas
- 📧 **Email** - Contact the maintainers directly

### **Reporting Issues**
When reporting issues, please include:
- Your operating system and Python version
- Dataset structure and sample data
- Error messages and stack traces
- Steps to reproduce the problem

## 🙏 Acknowledgments

- **OpenAI** for providing the GPT-4 API
- **LangChain** for the excellent AI agent framework
- **FastAPI** for the modern web framework
- **Pandas** for data manipulation capabilities
- **The open-source community** for inspiration and tools

## 📊 Project Stats

![GitHub stars](https://img.shields.io/github/stars/yourusername/time-series-ai-agent)
![GitHub forks](https://img.shields.io/github/forks/yourusername/time-series-ai-agent)
![GitHub issues](https://img.shields.io/github/issues/yourusername/time-series-ai-agent)
![GitHub pull requests](https://img.shields.io/github/issues-pr/yourusername/time-series-ai-agent)

---

**Built with ❤️ using FastAPI, LangChain, and modern web technologies**

*If this project helps you, please give it a ⭐ star on GitHub!*
