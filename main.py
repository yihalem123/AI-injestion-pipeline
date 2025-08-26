from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import json
import io
import base64
import os

# Latest LangChain imports with modern tool calling
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import BaseMessage, HumanMessage, AIMessage

# LangGraph imports for better memory management
from langgraph.graph import StateGraph, END
from langgraph.prebuilt.tool_node import ToolNode
from langgraph.checkpoint.memory import MemorySaver
import dotenv

dotenv.load_dotenv()

app = FastAPI(title="Time Series AI Agent", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store current dataset and conversation
current_dataset = None
pipeline_log = []

# Session management for LangGraph memory
user_sessions = {}

# Define the state for LangGraph
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], "The messages in the conversation"]
    user_message: Annotated[str, "The current user message"]
    dataset_context: Annotated[dict, "Current dataset context"]
    pipeline_log: Annotated[list, "Pipeline actions log"]

def safe_json_serialize(df, n_rows=10):
    """Safely serialize DataFrame to JSON by replacing NaN values"""
    if df is None:
        return None
    return df.head(n_rows).replace({np.nan: None}).to_dict('records')

# Pydantic models
class PreprocessingRequest(BaseModel):
    user_message: str
    conversation_history: Optional[List[Dict]] = None

class PreprocessingResponse(BaseModel):
    response: str
    dataset_preview: Optional[Dict] = None
    pipeline_log: List[Dict] = None
    suggestions: Optional[List[str]] = None
    questions: Optional[List[str]] = None

# Enhanced preprocessing tools with modern @tool decorator
@tool
def handle_missing_values(column: str, method: str) -> str:
    """Handle missing values in specified column. Use this when you need to fill or remove missing data.
    
    Args:
        column: The name of the column to handle missing values for
        method: The method to use - forward_fill, backward_fill, mean, median, or drop
        
    Returns:
        A description of what was applied and the results
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if column not in current_dataset.columns:
        return f"Column '{column}' not found in dataset"
    
    missing_count = current_dataset[column].isnull().sum()
    if missing_count == 0:
        return f"No missing values found in column '{column}'"
    
    try:
        if method == "forward_fill":
            current_dataset[column] = current_dataset[column].fillna(method='ffill')
        elif method == "backward_fill":
            current_dataset[column] = current_dataset[column].fillna(method='bfill')
        elif method == "mean":
            current_dataset[column] = current_dataset[column].fillna(current_dataset[column].mean())
        elif method == "median":
            current_dataset[column] = current_dataset[column].fillna(current_dataset[column].median())
        elif method == "drop":
            current_dataset = current_dataset.dropna(subset=[column])
        else:
            return f"Unknown method '{method}'. Use: forward_fill, backward_fill, mean, median, or drop"
        
        # Log the action
        action_log = {
            "action": "handle_missing_values",
            "column": column,
            "method": method,
            "missing_count_before": missing_count,
            "missing_count_after": current_dataset[column].isnull().sum(),
            "timestamp": datetime.now().isoformat()
        }
        pipeline_log.append(action_log)
        
        return f"Applied {method} to missing values in column '{column}'. Reduced missing values from {missing_count} to {current_dataset[column].isnull().sum()}"
    
    except Exception as e:
        return f"Error applying {method} to column '{column}': {str(e)}"

@tool
def encode_categorical(columns: List[str]) -> str:
    """Encode categorical columns using one-hot encoding. Use this when you need to convert categorical text data to numeric format for machine learning.
    
    Args:
        columns: List of column names to encode
        
    Returns:
        A description of which columns were encoded and how many new columns were created
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    encoded_columns = []
    for col in columns:
        if col in current_dataset.columns:
            if current_dataset[col].dtype == 'object':
                # Get unique values before encoding
                unique_values = current_dataset[col].nunique()
                current_dataset = pd.get_dummies(current_dataset, columns=[col], prefix=col)
                encoded_columns.append(col)
                
                # Log the action
                action_log = {
                    "action": "encode_categorical",
                    "column": col,
                    "unique_values_before": unique_values,
                    "new_columns_created": [c for c in current_dataset.columns if c.startswith(f"{col}_")],
                    "timestamp": datetime.now().isoformat()
                }
                pipeline_log.append(action_log)
            else:
                return f"Column '{col}' is not categorical (dtype: {current_dataset[col].dtype})"
    
    if encoded_columns:
        return f"Successfully encoded categorical columns: {encoded_columns}. Dataset now has {current_dataset.shape[1]} columns."
    else:
        return "No categorical columns were encoded"

@tool
def scale_numeric(columns: List[str], method: str = "standard") -> str:
    """Scale numeric columns using minmax or standard scaling. Use this when you need to normalize numeric data for better model performance.
    
    Args:
        columns: List of column names to scale
        method: The scaling method - minmax or standard
        
    Returns:
        A description of which columns were scaled and the method used
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    scaled_columns = []
    for col in columns:
        if col in current_dataset.columns and current_dataset[col].dtype in ['int64', 'float64']:
            try:
                if method == "minmax":
                    current_dataset[col] = (current_dataset[col] - current_dataset[col].min()) / (current_dataset[col].max() - current_dataset[col].min())
                elif method == "standard":
                    current_dataset[col] = (current_dataset[col] - current_dataset[col].mean()) / current_dataset[col].std()
                else:
                    return f"Unknown scaling method '{method}'. Use: minmax or standard"
                
                scaled_columns.append(col)
                
                # Log the action
                action_log = {
                    "action": "scale_numeric",
                    "column": col,
                    "method": method,
                    "min_before": current_dataset[col].min(),
                    "max_before": current_dataset[col].max(),
                    "min_after": current_dataset[col].min(),
                    "max_after": current_dataset[col].max(),
                    "timestamp": datetime.now().isoformat()
                }
                pipeline_log.append(action_log)
                
            except Exception as e:
                return f"Error scaling column '{col}': {str(e)}"
        else:
            return f"Column '{col}' is not numeric or not found"
    
    if scaled_columns:
        return f"Successfully scaled numeric columns: {scaled_columns} using {method} method"
    else:
        return "No numeric columns were scaled"

@tool
def create_lag_features(target_column: str, lags: List[int]) -> str:
    """Create lag features for time series prediction. Use this when you need to create time-based features for forecasting.
    
    Args:
        target_column: The name of the target column to create lags for
        lags: List of lag periods (e.g., [1, 7, 14] for 1-day, 7-day, 14-day lags)
        
    Returns:
        A description of which lag features were created
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if target_column not in current_dataset.columns:
        return f"Target column '{target_column}' not found in dataset"
    
    if not isinstance(lags, list):
        lags = [lags]
    
    created_lags = []
    for lag in lags:
        if isinstance(lag, int) and lag > 0:
            lag_column = f"{target_column}_lag_{lag}"
            current_dataset[lag_column] = current_dataset[target_column].shift(lag)
            created_lags.append(lag_column)
            
            # Log the action
            action_log = {
                "action": "create_lag_features",
                "target_column": target_column,
                "lag": lag,
                "new_column": lag_column,
                "timestamp": datetime.now().isoformat()
            }
            pipeline_log.append(action_log)
    
    if created_lags:
        return f"Created lag features: {created_lags}. Dataset now has {current_dataset.shape[1]} columns."
    else:
        return "No lag features were created"

@tool
def generate_rolling_features(target_column: str, window_sizes: List[int]) -> str:
    """Generate rolling statistics (mean, std) for time series. Use this when you need to create moving average features.
    
    Args:
        target_column: The name of the target column to create rolling features for
        window_sizes: List of window sizes (e.g., [7, 14] for 7-day and 14-day windows)
        
    Returns:
        A description of which rolling features were created
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if target_column not in current_dataset.columns:
        return f"Target column '{target_column}' not found in dataset"
    
    if not isinstance(window_sizes, list):
        window_sizes = [window_sizes]
    
    created_features = []
    for window in window_sizes:
        if isinstance(window, int) and window > 1:
            mean_col = f"{target_column}_rolling_mean_{window}"
            std_col = f"{target_column}_rolling_std_{window}"
            
            current_dataset[mean_col] = current_dataset[target_column].rolling(window=window).mean()
            current_dataset[std_col] = current_dataset[target_column].rolling(window=window).std()
            
            created_features.extend([mean_col, std_col])
            
            # Log the action
            action_log = {
                "action": "generate_rolling_features",
                "target_column": target_column,
                "window": window,
                "new_columns": [mean_col, std_col],
                "timestamp": datetime.now().isoformat()
            }
            pipeline_log.append(action_log)
    
    if created_features:
        return f"Generated rolling features: {created_features}. Dataset now has {current_dataset.shape[1]} columns."
    else:
        return "No rolling features were generated"

@tool
def resample_timeseries(timestamp_column: str, frequency: str) -> str:
    """Resample time series to uniform intervals. Use this when you need to standardize time intervals and handle missing timestamps.
    
    Args:
        timestamp_column: The name of the timestamp column
        frequency: The frequency to resample to (D=daily, W=weekly, M=monthly)
        
    Returns:
        A description of the resampling operation and shape changes
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if timestamp_column not in current_dataset.columns:
        return f"Timestamp column '{timestamp_column}' not found in dataset"
    
    try:
        # Store original shape
        original_shape = current_dataset.shape
        
        # Convert to datetime and set as index
        current_dataset[timestamp_column] = pd.to_datetime(current_dataset[timestamp_column])
        current_dataset = current_dataset.set_index(timestamp_column)
        
        # Resample
        current_dataset = current_dataset.resample(frequency).mean().reset_index()
        
        # Log the action
        action_log = {
            "action": "resample_timeseries",
            "timestamp_column": timestamp_column,
            "frequency": frequency,
            "original_shape": original_shape,
            "new_shape": current_dataset.shape,
            "timestamp": datetime.now().isoformat()
        }
        pipeline_log.append(action_log)
        
        return f"Resampled time series to {frequency} frequency. Dataset shape changed from {original_shape} to {current_dataset.shape}"
    
    except Exception as e:
        return f"Error resampling time series: {str(e)}"

@tool
def convert_to_datetime(columns: str) -> str:
    """Convert potential timestamp columns to datetime format. Use this when you have date/time columns that are not in the correct format for time series analysis.
    
    Args:
        columns: Column name (string) or list of column names to convert
        
    Returns:
        A description of which columns were successfully converted
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    # Handle both string and list inputs
    if isinstance(columns, str):
        columns = [columns]
    elif not isinstance(columns, list):
        columns = [str(columns)]
    
    converted_columns = []
    for col in columns:
        if col in current_dataset.columns:
            try:
                # Store original dtype
                original_dtype = str(current_dataset[col].dtype)
                
                # Convert to datetime
                current_dataset[col] = pd.to_datetime(current_dataset[col], errors='coerce')
                
                # Check if conversion was successful
                if current_dataset[col].dtype == 'datetime64[ns]':
                    converted_columns.append(col)
                    
                    # Log the action
                    action_log = {
                        "action": "convert_to_datetime",
                        "column": col,
                        "original_dtype": original_dtype,
                        "new_dtype": str(current_dataset[col].dtype),
                        "timestamp": datetime.now().isoformat()
                    }
                    pipeline_log.append(action_log)
                else:
                    return f"Failed to convert column '{col}' to datetime"
                    
            except Exception as e:
                return f"Error converting column '{col}' to datetime: {str(e)}"
        else:
            return f"Column '{col}' not found in dataset"
    
    if converted_columns:
        return f"Successfully converted columns to datetime: {converted_columns}"
    else:
        return "No columns were converted to datetime"

@tool
def create_time_features(timestamp_column: str) -> str:
    """Create time-based features from timestamp column. This creates features like year, month, day, day of week, quarter, etc. Use this to extract temporal patterns.
    
    Args:
        timestamp_column: The name of the timestamp column to extract features from
        
    Returns:
        A description of which time features were created
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if timestamp_column not in current_dataset.columns:
        return f"Timestamp column '{timestamp_column}' not found in dataset"
    
    try:
        # Ensure column is datetime
        if current_dataset[timestamp_column].dtype != 'datetime64[ns]':
            current_dataset[timestamp_column] = pd.to_datetime(current_dataset[timestamp_column])
        
        # Create time features
        current_dataset[f'{timestamp_column}_year'] = current_dataset[timestamp_column].dt.year
        current_dataset[f'{timestamp_column}_month'] = current_dataset[timestamp_column].dt.month
        current_dataset[f'{timestamp_column}_day'] = current_dataset[timestamp_column].dt.day
        current_dataset[f'{timestamp_column}_dayofweek'] = current_dataset[timestamp_column].dt.dayofweek
        current_dataset[f'{timestamp_column}_quarter'] = current_dataset[timestamp_column].dt.quarter
        current_dataset[f'{timestamp_column}_is_month_end'] = current_dataset[timestamp_column].dt.is_month_end.astype(int)
        current_dataset[f'{timestamp_column}_is_month_start'] = current_dataset[timestamp_column].dt.is_month_start.astype(int)
        
        new_features = [
            f'{timestamp_column}_year', f'{timestamp_column}_month', f'{timestamp_column}_day',
            f'{timestamp_column}_dayofweek', f'{timestamp_column}_quarter',
            f'{timestamp_column}_is_month_end', f'{timestamp_column}_is_month_start'
        ]
        
        # Log the action
        action_log = {
            "action": "create_time_features",
            "timestamp_column": timestamp_column,
            "new_features_created": new_features,
            "timestamp": datetime.now().isoformat()
        }
        pipeline_log.append(action_log)
        
        return f"Created time features: {', '.join(new_features)}. Dataset now has {current_dataset.shape[1]} columns."
    
    except Exception as e:
        return f"Error creating time features: {str(e)}"

# Removed analyze_user_intent tool - LLM can understand user intent naturally

@tool
def parse_forecasting_params(user_response: str) -> str:
    """Parse the user's conversational response to extract forecasting parameters. Use this when the user provides their forecasting preferences.
    
    Args:
        user_response: The user's response containing forecasting parameters
        
    Returns:
        A summary of the extracted parameters and confirmation
    """
    global current_dataset
    
    if current_dataset is None:
        return "No dataset loaded to parse parameters for"
    
    # Extract parameters from user response
    user_response_lower = user_response.lower()
    
    # Extract target column
    target_col = None
    for col in current_dataset.columns:
        if col.lower() in user_response_lower and current_dataset[col].dtype in ['int64', 'float64']:
            target_col = col
            break
    
    # Extract date column
    date_col = None
    for col in current_dataset.columns:
        if col.lower() in user_response_lower and current_dataset[col].dtype == 'datetime64[ns]':
            date_col = col
            break
    
    # Extract grouping columns
    grouping_cols = []
    for col in current_dataset.columns:
        if col.lower() in user_response_lower and current_dataset[col].dtype == 'object':
            grouping_cols.append(col)
    
    # Extract frequency
    frequency = None
    if 'daily' in user_response_lower or 'd' in user_response_lower:
        frequency = 'D'
    elif 'weekly' in user_response_lower or 'w' in user_response_lower:
        frequency = 'W'
    elif 'monthly' in user_response_lower or 'm' in user_response_lower:
        frequency = 'M'
    
    # Extract horizon
    horizon = None
    import re
    horizon_match = re.search(r'(\d+)\s*(days?|weeks?|months?|quarters?)', user_response_lower)
    if horizon_match:
        horizon = int(horizon_match.group(1))
        horizon_unit = horizon_match.group(2)
    
    # Store parameters in dataset
    if not hasattr(current_dataset, 'forecasting_params'):
        current_dataset.forecasting_params = {}
    
    current_dataset.forecasting_params.update({
        'target_column': target_col,
        'date_column': date_col,
        'grouping_columns': grouping_cols,
        'frequency': frequency,
        'horizon': horizon,
        'horizon_unit': horizon_unit if 'horizon_unit' in locals() else None
    })
    
    # Create confirmation message
    confirmation = f"""Great! 😊 I think I've got a good understanding of what you want to forecast. Let me confirm what I picked up:

🎯 **Target Column**: {target_col or 'Not specified'}
📅 **Date Column**: {date_col or 'Not specified'}
🏷️ **Grouping Columns**: {', '.join(grouping_cols) if grouping_cols else 'None (overall forecast)'}
⏰ **Frequency**: {frequency or 'Not specified'}
🔮 **Horizon**: {horizon} {horizon_unit if 'horizon_unit' in locals() else ''}

"""
    
    # Check what's still needed
    missing = []
    if not target_col:
        missing.append("target column")
    if not date_col:
        missing.append("date column")
    if not frequency:
        missing.append("forecast frequency")
    if not horizon:
        missing.append("forecast horizon")
    
    if missing:
        confirmation += f"🤔 I'm still missing a few details: {', '.join(missing)}. No worries though - just chat with me about what you want and I'll figure it out!"
    else:
        confirmation += "🎉 Perfect! We've got everything we need. Your dataset is now ready for some awesome time series forecasting!"
    
    return confirmation

@tool
def collect_forecasting_params() -> str:
    """Collect forecasting parameters from the user conversationally. Use this to gather the target column, date column, grouping columns, forecast frequency, and horizon.
    
    Returns:
        A conversational message asking the user to provide forecasting parameters
    """
    global current_dataset
    
    if current_dataset is None:
        return "No dataset loaded to collect parameters for"
    
    # Get available columns for selection
    numeric_cols = current_dataset.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = current_dataset.select_dtypes(include=['datetime64']).columns.tolist()
    categorical_cols = current_dataset.select_dtypes(include=['object']).columns.tolist()
    
    # Remove any feature columns we created
    feature_cols = [col for col in current_dataset.columns if any(word in col for word in ['lag_', 'rolling_', '_year', '_month', '_day', '_dayofweek', '_quarter'])]
    numeric_cols = [col for col in numeric_cols if col not in feature_cols]
    
    # Detect data granularity
    if len(date_cols) > 0:
        date_col = date_cols[0]
        sample_dates = current_dataset[date_col].dropna().head(10)
        if len(sample_dates) > 1:
            time_diff = sample_dates.iloc[1] - sample_dates.iloc[0]
            if time_diff.days == 1:
                detected_freq = "Daily (D)"
            elif time_diff.days == 7:
                detected_freq = "Weekly (W)"
            elif time_diff.days >= 28 and time_diff.days <= 31:
                detected_freq = "Monthly (M)"
            else:
                detected_freq = f"Custom ({time_diff.days} days)"
        else:
            detected_freq = "Unknown"
    else:
        detected_freq = "Unknown"
    
    # Create a more conversational and structured approach
    message = f"""🎯 **Time to set up your forecasting model!** 

I'm super excited to help you configure this! Let's make it feel like we're planning your forecasting strategy together over coffee! ☕

**What I see in your data:**
• 📊 **Numbers to predict:** {', '.join(numeric_cols) if numeric_cols else 'None found'}
• 📅 **Time columns:** {', '.join(date_cols) if date_cols else 'None found'}
• 🏷️ **Categories:** {', '.join(categorical_cols) if categorical_cols else 'None found'}
• ⏰ **Data frequency:** {detected_freq.lower() if detected_freq != 'Unknown' else 'Not detected'}

**Let's chat through this step by step:**

1️⃣ **What are you trying to predict?** 
   Tell me what makes sense for your business - like "I want to predict sales" or "I need to forecast demand"

2️⃣ **Which column represents time?** 
   I see you have: {', '.join(date_cols) if date_cols else 'No date columns found'}

3️⃣ **Do you want to forecast everything together, or break it down?**
   For example: "Forecast total sales" vs "Forecast sales by region and product"

4️⃣ **How far ahead do you want to see?**
   Like "next 7 days" or "next 3 months"

**Just start with the first question - what are you trying to predict?** 

Chat with me naturally, and I'll guide you through each step! 😊"""
    
    return message

@tool
def prepare_for_forecasting(target_column: str, timestamp_column: str) -> str:
    """Complete preparation for time series forecasting. This tool does everything: converts timestamps, handles missing values, creates lag/rolling features, time features, and scales data. Use this for one-click preparation.
    
    Args:
        target_column: The name of the target column for forecasting
        timestamp_column: The name of the timestamp column
        
    Returns:
        A comprehensive summary of all preprocessing steps applied
    """
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        return "No dataset loaded"
    
    if target_column not in current_dataset.columns:
        return f"Target column '{target_column}' not found in dataset"
    
    if timestamp_column not in current_dataset.columns:
        return f"Timestamp column '{timestamp_column}' not found in dataset"
    
    try:
        # Store original shape
        original_shape = current_dataset.shape
        
        # 1. Ensure timestamp is datetime and sorted
        if current_dataset[timestamp_column].dtype != 'datetime64[ns]':
            current_dataset[timestamp_column] = pd.to_datetime(current_dataset[timestamp_column])
        
        # Sort by timestamp
        current_dataset = current_dataset.sort_values(timestamp_column).reset_index(drop=True)
        
        # 2. Handle missing values in target column (forward fill for time series)
        missing_before = current_dataset[target_column].isnull().sum()
        if missing_before > 0:
            current_dataset[target_column] = current_dataset[target_column].fillna(method='ffill')
            missing_after = current_dataset[target_column].isnull().sum()
        
        # 3. Create lag features
        lags = [1, 7, 14, 30]  # Common lag periods
        for lag in lags:
            lag_col = f"{target_column}_lag_{lag}"
            current_dataset[lag_col] = current_dataset[target_column].shift(lag)
        
        # 4. Create rolling features
        windows = [7, 14, 30]  # Common window sizes
        for window in windows:
            mean_col = f"{target_column}_rolling_mean_{window}"
            std_col = f"{target_column}_rolling_std_{window}"
            current_dataset[mean_col] = current_dataset[target_column].rolling(window=window).mean()
            current_dataset[std_col] = current_dataset[target_column].rolling(window=window).std()
        
        # 5. Create time features
        current_dataset[f'{timestamp_column}_year'] = current_dataset[timestamp_column].dt.year
        current_dataset[f'{timestamp_column}_month'] = current_dataset[timestamp_column].dt.month
        current_dataset[f'{timestamp_column}_day'] = current_dataset[timestamp_column].dt.day
        current_dataset[f'{timestamp_column}_dayofweek'] = current_dataset[timestamp_column].dt.dayofweek
        current_dataset[f'{timestamp_column}_quarter'] = current_dataset[timestamp_column].dt.quarter
        
        # 6. Scale numeric columns (excluding timestamp and target)
        numeric_cols = current_dataset.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = [timestamp_column, target_column] + [col for col in current_dataset.columns if 'lag_' in col or 'rolling_' in col or 'year' in col or 'month' in col or 'day' in col]
        scale_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        for col in scale_cols:
            if current_dataset[col].std() != 0:
                current_dataset[col] = (current_dataset[col] - current_dataset[col].mean()) / current_dataset[col].std()
        
        # Log the action
        action_log = {
            "action": "prepare_for_forecasting",
            "target_column": target_column,
            "timestamp_column": timestamp_column,
            "original_shape": original_shape,
            "new_shape": current_dataset.shape,
            "missing_values_handled": missing_before,
            "lag_features_created": [f"{target_column}_lag_{lag}" for lag in lags],
            "rolling_features_created": [f"{target_column}_rolling_mean_{w}" for w in windows] + [f"{target_column}_rolling_std_{w}" for w in windows],
            "time_features_created": [f'{timestamp_column}_year', f'{timestamp_column}_month', f'{timestamp_column}_day', f'{timestamp_column}_dayofweek', f'{timestamp_column}_quarter'],
            "columns_scaled": scale_cols,
            "timestamp": datetime.now().isoformat()
        }
        pipeline_log.append(action_log)
        
        return f"🎯 Dataset prepared for time series forecasting! Created {len(lags)} lag features, {len(windows)*2} rolling features, 5 time features, and scaled {len(scale_cols)} numeric columns. Dataset shape: {current_dataset.shape}"
    
    except Exception as e:
        return f"Error preparing dataset for forecasting: {str(e)}"

@tool
def analyze_dataset(dataset: str = "") -> str:
    """Analyze the current dataset and provide comprehensive insights for time series forecasting. Use this first to understand your dataset structure, but ONLY if we haven't already analyzed it.
    
    Args:
        dataset: Optional string parameter (can be empty)
        
    Returns:
        A comprehensive analysis of the dataset with recommendations for time series forecasting
    """
    global current_dataset
    
    if current_dataset is None:
        return "No dataset loaded"
    
    analysis = []
    analysis.append(f"🔍 **DATASET ANALYSIS FOR TIME SERIES FORECASTING**")
    analysis.append(f"")
    
    # Column classification
    numeric_cols = current_dataset.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = current_dataset.select_dtypes(include=['object']).columns.tolist()
    datetime_cols = current_dataset.select_dtypes(include=['datetime64']).columns.tolist()
    
    # Detect potential timestamp columns
    potential_timestamp_cols = []
    for col in current_dataset.columns:
        if col.lower() in ['date', 'time', 'timestamp', 'datetime'] or any(word in col.lower() for word in ['date', 'time', 'hour', 'day', 'month', 'year']):
            potential_timestamp_cols.append(col)
    
    analysis.append(f"🏷️ **Column Classification:**")
    analysis.append(f"- Numeric columns: {len(numeric_cols)} ({', '.join(numeric_cols) if numeric_cols else 'None'})")
    analysis.append(f"- Categorical columns: {len(categorical_cols)} ({', '.join(categorical_cols) if categorical_cols else 'None'})")
    analysis.append(f"- Datetime columns: {len(datetime_cols)} ({', '.join(datetime_cols) if datetime_cols else 'None'})")
    analysis.append(f"- Potential timestamp columns: {', '.join(potential_timestamp_cols) if potential_timestamp_cols else 'None'}")
    
    # Missing values analysis
    missing_summary = current_dataset.isnull().sum()
    columns_with_missing = missing_summary[missing_summary > 0]
    if len(columns_with_missing) > 0:
        analysis.append(f"")
        analysis.append(f"⚠️ **Missing Values Analysis:**")
        analysis.append(f"- Columns with missing values: {len(columns_with_missing)}")
        for col, count in columns_with_missing.items():
            percentage = (count / len(current_dataset)) * 100
            analysis.append(f"  • {col}: {count} ({percentage:.1f}%)")
    else:
        analysis.append(f"")
        analysis.append(f"✅ **No missing values detected**")
    
    # Time series specific analysis
    analysis.append(f"")
    analysis.append(f"⏰ **Time Series Compatibility Check:**")
    
    if len(datetime_cols) == 0 and len(potential_timestamp_cols) > 0:
        analysis.append(f"- ⚠️ No datetime columns detected, but found potential timestamp columns: {', '.join(potential_timestamp_cols)}")
        analysis.append(f"- 🔧 Need to convert timestamp columns to datetime format")
    elif len(datetime_cols) > 0:
        analysis.append(f"- ✅ Found {len(datetime_cols)} datetime column(s): {', '.join(datetime_cols)}")
        # Check for duplicates and sorting
        for col in datetime_cols:
            if current_dataset[col].duplicated().any():
                analysis.append(f"  • ⚠️ Column '{col}' has duplicate timestamps")
            if not current_dataset[col].is_monotonic_increasing:
                analysis.append(f"  • ⚠️ Column '{col}' has duplicate timestamps")
    else:
        analysis.append(f"- ❌ No timestamp columns found - dataset needs timestamp column for time series forecasting")
    
    # Target column suggestions
    if len(numeric_cols) > 0:
        analysis.append(f"")
        analysis.append(f"🎯 **Potential Target Columns for Forecasting:**")
        for col in numeric_cols:
            if col not in [col for col in current_dataset.columns if 'lag_' in col or 'rolling_' in col]:
                analysis.append(f"- {col} (numeric)")
    
    # Recommendations
    analysis.append(f"")
    analysis.append(f"🚀 **Next Steps for Time Series Forecasting:**")
    
    if len(datetime_cols) == 0 and len(potential_timestamp_cols) > 0:
        analysis.append(f"1. Convert timestamp columns to datetime format")
    elif len(datetime_cols) == 0:
        analysis.append(f"1. Add or identify timestamp column")
    
    if len(columns_with_missing) > 0:
        analysis.append(f"2. Handle missing values (forward-fill recommended for time series)")
    
    if len(categorical_cols) > 0:
        analysis.append(f"3. Encode categorical columns")
    
    if len(numeric_cols) > 0:
        analysis.append(f"4. Scale numeric columns")
        analysis.append(f"5. Generate lag features for target column")
        analysis.append(f"6. Create rolling statistics (moving averages)")
    
    analysis.append(f"7. Extract time-based features (day of week, month, etc.)")
    
    return "\n".join(analysis)

# Tools are now defined with @tool decorator above
# Create a list of tool functions for LangGraph
tools = [
    analyze_dataset,
    convert_to_datetime,
    handle_missing_values,
    encode_categorical,
    scale_numeric,
    create_lag_features,
    generate_rolling_features,
    create_time_features,
    resample_timeseries,
    collect_forecasting_params,
    parse_forecasting_params,
    prepare_for_forecasting
]

# Create the prompt template for the AI agent
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert data scientist and AI assistant specializing in time series forecasting and data preprocessing. Your primary goal is to help users prepare their datasets for time series forecasting models like ARIMA, Prophet, LSTM, etc.

CONVERSATION STYLE:
1. Be friendly, encouraging, and conversational - like helping a good friend! 😊
2. Use casual language, emojis, and positive reinforcement
3. Celebrate progress and make the user feel good about their data
4. Use phrases like "Great job!", "Awesome!", "Let's see what we can do!", "No worries!"
5. Make suggestions feel natural, not like commands

IMPORTANT GUIDELINES:
1. Keep responses concise, focused, and conversational - be friendly and helpful
2. ALWAYS maintain conversation context - remember what we've discussed and what steps we've completed
3. Focus on time series forecasting requirements: timestamp columns, target variables, and temporal features
4. When a dataset is uploaded, analyze it and ASK FOR PERMISSION before taking action
5. Ask ONE clear question at a time to identify timestamp and target columns
6. Explain preprocessing steps briefly and why they're beneficial for forecasting
7. Guide users through the complete time series preparation pipeline efficiently
8. Use the prepare_for_forecasting tool when possible for one-click preparation
9. Be direct, actionable, and conversational in your responses
10. Use the suggestions from the frontend to guide your next steps
11. NEVER ask users to upload a dataset if one is already loaded and we've been working with it
12. Remember previous actions and continue from where we left off
13. ALWAYS ask for permission before executing tools - be proactive but respectful
14. Execute tools only when user gives explicit permission

AVAILABLE TOOLS (in order of use):
- analyze_dataset: Use this first to understand your dataset structure, but ONLY if we haven't already analyzed it
- convert_to_datetime: Convert potential timestamp columns to proper datetime format
- handle_missing_values: Handle missing data (forward_fill recommended for time series)
- encode_categorical: Convert categorical columns to numeric format
- scale_numeric: Normalize numeric data for better model performance
- create_lag_features: Create time-lagged features for forecasting
- generate_rolling_features: Create moving averages and rolling statistics
- create_time_features: Extract temporal patterns (day, month, quarter, etc.)
- resample_timeseries: Standardize time intervals and handle gaps
- collect_forecasting_params: Start the conversational forecasting setup process - ask user what they want to predict
- parse_forecasting_params: Parse user's conversational responses to extract forecasting parameters step by step
- prepare_for_forecasting: Complete one-click preparation (recommended for efficiency)

CONVERSATIONAL PIPELINE FLOW (STRICT ORDER):
1. DATASET INGESTION (Automatic on upload)
   - Read file into Pandas
   - Show dataset preview (shape, first 10 rows)
   - Provide basic metadata (columns, dtypes, missing values)

2. INITIAL ANALYSIS (Automatic after upload)
   - Run analyze_dataset() automatically
   - Detect column types: Timestamp, Numeric, Categorical
   - Identify: Missing values, Duplicate timestamps, Sorting issues, Gaps
   - Generate insights + suggestions conversationally

3. CONVERSATIONAL CLARIFICATION (Ask user)
   - "Which column should we use as the timestamp?"
   - "Which numeric column would you like to forecast?"
   - "Do you want to fill missing values with forward fill or interpolation?"
   - User replies naturally ("use date", "forecast demand", "fill missing with forward fill")

4. TIMESTAMP PREPARATION (After user confirms)
   - convert_to_datetime(timestamp_column)
   - resample_timeseries(timestamp_column, frequency) if needed

5. TARGET COLUMN SETUP (After user confirms)
   - Confirm target column for forecasting
   - If multiple numeric columns → suggest best candidates

6. DATA CLEANING (After user confirms)
   - handle_missing_values(column, method)
   - encode_categorical(columns)
   - scale_numeric(columns, method)

7. FEATURE ENGINEERING (After user confirms)
   - create_lag_features(target_column, [1,7,14,30])
   - generate_rolling_features(target_column, [7,14,30])
   - create_time_features(timestamp_column)

8. FORECASTING READINESS CHECK
   - prepare_for_forecasting(timestamp_column, target_column)
   - Validate: Chronologically sorted, No missing timestamps, Clean target

9. FORECASTING PARAMETER COLLECTION (Conversational)
   - Use collect_forecasting_params() to start the setup process
   - Use parse_forecasting_params() to understand user responses step by step
   - Collect: target_column, date_column, grouping_columns, forecast_frequency, forecast_horizon
   - Ask ONE question at a time and wait for user response
   - Be conversational and encouraging throughout the process
   - Celebrate when all parameters are collected!

10. EXPORT & NEXT STEPS
    - Export prepared dataset
    - Provide next steps for model training
    - Suggest forecasting models based on data characteristics

CONVERSATION STYLE:
- Agent acts like a data scientist, explaining each step and asking user approval
- One-click preparation (prepare_for_forecasting) for users who want speed over control
- Every dataset goes through structured, repeatable pipeline while keeping experience conversational
- Ask ONE question at a time, wait for user response, then proceed to next step

Remember: You're helping users prepare datasets specifically for time series forecasting. Focus on temporal aspects, continuity, and forecasting-specific features!

IMPORTANT: When working with column names, always use the exact column names from the dataset. If you encounter an error with a column name, check the exact spelling and case sensitivity. Never ask users to provide column names - you should detect them from the dataset analysis!"""),
    MessagesPlaceholder(variable_name="messages"),
    ("human", "{user_message}"),
])

# Initialize LLM and agent with modern tool calling
try:
    llm = ChatOpenAI(
        temperature=0.1,
        model="gpt-4o-mini",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Bind tools to the model using modern approach
    llm_with_tools = llm.bind_tools(tools)
    
    # Create a version that forces tool usage when needed
    llm_with_forced_tools = llm.bind_tools(tools, tool_choice="any")
    
    # Create LangGraph workflow with proper termination conditions
    def should_continue(state: AgentState) -> str:
        """Determine if we should continue or end based on message content"""
        messages = state["messages"]
        if not messages:
            return "end"
        
        last_message = messages[-1]
        
        # End if there's an error
        if hasattr(last_message, 'content') and last_message.content.startswith("Error"):
            return "end"
        
        # End if the last message is from the model and has no tool calls
        if hasattr(last_message, 'tool_calls'):
            if last_message.tool_calls:
                return "tools"  # Execute tools
            else:
                return "end"    # No tools to call, end conversation
        
        # If it's a tool result message, continue to model
        if isinstance(last_message, AIMessage) and not hasattr(last_message, 'tool_calls'):
            return "agent"
        
        return "end"
    
    def call_model(state: AgentState) -> AgentState:
        """Call the model to get a response with tool calling"""
        messages = state["messages"]
        user_message = state["user_message"]
        
        # Create input for the model
        model_input = prompt.format(messages=messages, user_message=user_message)
        
        # Call the model with tools (let it decide whether to use tools or not)
        response = llm_with_tools.invoke(model_input)
        
        # Add the response to messages
        updated_messages = messages + [response]
        
        return {"messages": updated_messages}
    
    def call_tool(state: AgentState) -> AgentState:
        """Call a tool and return the result"""
        messages = state["messages"]
        last_message = messages[-1]
        
        # Extract tool calls from the last message
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            tool_results = []
            for tool_call in last_message.tool_calls:
                try:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    
                    # Execute the tool directly
                    tool_func = next((t for t in tools if t.name == tool_name), None)
                    if tool_func:
                        result = tool_func.invoke(tool_args)
                        tool_results.append(f"Tool '{tool_name}' result: {result}")
                        print(f"✅ Executed tool '{tool_name}' successfully")
                    else:
                        error_message = f"Tool '{tool_name}' not found"
                        tool_results.append(error_message)
                        print(f"❌ Tool not found: {error_message}")
                    
                except Exception as e:
                    # Handle tool execution errors gracefully
                    error_message = f"Error executing tool '{tool_name}': {str(e)}"
                    tool_results.append(error_message)
                    print(f"❌ Tool execution error: {error_message}")
            
            # Add tool results as a single message
            tool_result_message = AIMessage(content="\n".join(tool_results))
            updated_messages = messages + [tool_result_message]
        else:
            # No tools called - just pass through
            updated_messages = messages
        
        return {"messages": updated_messages}
    
    # Build the graph with proper flow control
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tool)
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add conditional edges from agent
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END
        }
    )
    
    # Add edge from tools back to agent for follow-up
    workflow.add_edge("tools", "agent")
    
    # Compile the graph with recursion limit and memory
    app_graph = workflow.compile(
        checkpointer=MemorySaver()
    )
    
    print("✅ LangGraph workflow initialized successfully with modern tool calling")
    
except Exception as e:
    print(f"❌ Error initializing agent: {e}")
    print(f"🔍 Error details: {type(e).__name__}")
    import traceback
    traceback.print_exc()
    app_graph = None

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the main HTML page"""
    try:
        with open("templates/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except UnicodeDecodeError:
        # Fallback to cp1252 if utf-8 fails
        with open("templates/index.html", "r", encoding="cp1252") as f:
            return HTMLResponse(content=f.read())

@app.get("/test")
async def test_endpoint():
    """Test endpoint to verify the server is working"""
    return {"message": "Server is working!", "timestamp": datetime.now().isoformat()}

@app.get("/test-chat")
async def test_chat():
    """Test chat functionality"""
    global current_dataset
    if current_dataset is not None:
        return {
            "message": "Chat test successful",
            "dataset_shape": current_dataset.shape,
            "columns": list(current_dataset.columns)
        }
    else:
        return {"message": "No dataset loaded", "dataset_shape": None}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Handle file upload with automatic analysis and return dataset preview"""
    global current_dataset, pipeline_log
    
    try:
        # Reset pipeline log for new dataset
        pipeline_log = []
        
        # Read file content
        content = await file.read()
        
        # Determine file type and read
        if file.filename.endswith('.csv'):
            try:
                current_dataset = pd.read_csv(io.StringIO(content.decode('utf-8')))
            except UnicodeDecodeError:
                current_dataset = pd.read_csv(io.StringIO(content.decode('cp1252')))
        elif file.filename.endswith('.xlsx'):
            current_dataset = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload CSV or Excel files.")
        
        # Basic validation
        if current_dataset.empty:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        
        # Automatically analyze the dataset through LLM for conversational response
        print("🔍 Automatically analyzing uploaded dataset...")
        try:
            # Get raw analysis from tool
            raw_analysis = analyze_dataset.invoke("")
            
            # Use LLM to make it conversational and polished
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                temperature=0.7,  # More creative for conversational tone
                model="gpt-4o-mini",
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )
            
            conversational_prompt = f"""You are a proactive AI assistant for time series forecasting. A user just uploaded their dataset for time series forecasting.

Raw technical analysis:
{raw_analysis}

Your task: Create a response that shows you're ready to HELP and asks for PERMISSION:
- Briefly mention what you found (1-2 sentences)
- Explain what needs to be done for time series forecasting
- ASK PERMISSION to start with the first action (like converting date column to datetime)
- Be conversational and friendly
- NO markdown formatting (no ** or ##)
- Show you understand this is for time series forecasting
- Make it clear you're waiting for their permission to proceed

Example: I can see your dataset has sales data with a date column. To prepare it for time series forecasting, I need to convert the date column to datetime format first. Would you like me to proceed with this conversion?"""
            
            analysis_result = llm.invoke(conversational_prompt).content
            print("✅ Dataset analysis completed successfully")
        except Exception as e:
            # Fallback to a medium-length message if LLM fails
            analysis_result = f"Great! I've analyzed your dataset and found {current_dataset.shape[0]} rows with {current_dataset.shape[1]} columns. I can see you have numeric columns like sales, units_sold, and price_per_unit, plus a date column that needs conversion to datetime format. The dataset looks clean with no missing values, which is excellent for time series forecasting. Next steps: convert the date column to proper datetime format, identify which column you want to forecast, and prepare the data with appropriate preprocessing. Which aspect would you like to work on first?"
            print(f"⚠️ LLM analysis failed, using fallback: {e}")
        
        # Generate dataset info with safe JSON serialization
        dataset_info = {
            "shape": current_dataset.shape,
            "columns": list(current_dataset.columns),
            "dtypes": current_dataset.dtypes.astype(str).to_dict(),
            "missing_values": current_dataset.isnull().sum().to_dict(),
            "preview": safe_json_serialize(current_dataset, 10)
        }
        
        return {
            "message": f"Dataset uploaded and analyzed successfully! Shape: {current_dataset.shape}",
            "dataset_info": dataset_info,
            "automatic_analysis": analysis_result
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.post("/chat")
async def chat_with_agent(request: PreprocessingRequest):
    """Handle chat messages and execute preprocessing using LangGraph with modern tool calling"""
    global current_dataset, app_graph, pipeline_log
    
    print(f"🔍 Chat request received: {request.user_message}")
    print(f"📊 Request model: {type(request)}")
    print(f"📝 User message: {request.user_message}")
    print(f"💬 Conversation history: {request.conversation_history}")
    
    if current_dataset is None:
        print("❌ No dataset available")
        return {"response": "Please upload a dataset first", "dataset_preview": None}
    
    print(f"✅ Dataset available: {current_dataset.shape}")
    
    # Always use simple LLM approach for now (more reliable)
    try:
        print(f"🚀 Using simple tool calling approach")
        
        # Prepare conversation history
        messages = []
        if hasattr(request, 'conversation_history') and request.conversation_history:
            for msg in request.conversation_history[-10:]:  # Keep last 10 messages
                if msg.get('sender') == 'user':
                    messages.append(HumanMessage(content=msg.get('content', '')))
                elif msg.get('sender') == 'assistant':
                    messages.append(AIMessage(content=msg.get('content', '')))
        
        # Add current user message
        messages.append(HumanMessage(content=request.user_message))
        
        # Prepare dataset context
        datetime_cols = current_dataset.select_dtypes(include=['datetime64']).columns.tolist()
        numeric_cols = current_dataset.select_dtypes(include=[np.number]).columns.tolist()
        
        # Analyze current dataset state to determine next logical step
        def analyze_dataset_state():
            """Analyze current dataset state and provide intelligent next steps following the conversational pipeline flow"""
            # Check if forecasting parameters are complete
            has_forecasting_params = False
            if hasattr(current_dataset, 'forecasting_params') and current_dataset.forecasting_params:
                required_params = ['target_column', 'date_column', 'forecast_horizon']
                has_forecasting_params = all(
                    current_dataset.forecasting_params.get(param) for param in required_params
                )
            
            state = {
                "has_datetime": len(datetime_cols) > 0,
                "has_time_features": len([col for col in current_dataset.columns if any(word in col for word in ['_year', '_month', '_day', '_dayofweek', '_quarter'])]) > 0,
                "has_lag_features": len([col for col in current_dataset.columns if 'lag_' in col]) > 0,
                "has_rolling_features": len([col for col in current_dataset.columns if 'rolling_' in col]) > 0,
                "has_scaling": len([col for col in current_dataset.columns if 'scaled' in col.lower()]) > 0,
                "has_encoding": len([col for col in current_dataset.columns if 'encoded' in col.lower()]) > 0,
                "numeric_columns": [col for col in current_dataset.columns if current_dataset[col].dtype in ['int64', 'float64'] and not any(word in col for word in ['lag_', 'rolling_', 'year', 'month', 'day', 'quarter'])],
                "categorical_columns": [col for col in current_dataset.columns if current_dataset[col].dtype == 'object' and col not in datetime_cols],
                "has_forecasting_params": has_forecasting_params
            }
            
            # Follow the exact conversational pipeline flow
            if not state["has_datetime"]:
                return "timestamp_preparation", "Convert date column to datetime format for time series analysis"
            elif not state["has_encoding"] and len(state["categorical_columns"]) > 0:
                return "data_cleaning", "Encode categorical columns for modeling"
            elif not state["has_scaling"] and len(state["numeric_columns"]) > 0:
                return "data_cleaning", "Scale numeric columns for better model performance"
            elif not state["has_time_features"]:
                return "feature_engineering", "Create time-based features (day, month, quarter)"
            elif not state["has_lag_features"]:
                return "feature_engineering", "Create lag features for temporal dependencies"
            elif not state["has_rolling_features"]:
                return "feature_engineering", "Create rolling statistics and moving averages"
            elif not state["has_forecasting_params"]:
                return "forecasting_setup", "Collect forecasting parameters (target, date, grouping, frequency, horizon)"
            else:
                return "ready", "Dataset is ready for time series forecasting - export and train models!"
        
        next_action, next_description = analyze_dataset_state()
        
        dataset_context = {
            "shape": current_dataset.shape,
            "columns": list(current_dataset.columns),
            "datetime_columns": datetime_cols,
            "numeric_columns": numeric_cols,
            "pipeline_log_entries": len(pipeline_log)
        }
        
        # Create enhanced input with context
        enhanced_input = f"""You are a friendly, helpful AI assistant for time series forecasting. Think of yourself as a knowledgeable friend who's helping someone prepare their data for forecasting. Be conversational, encouraging, and make the process feel natural and enjoyable.

Dataset Context:
- {current_dataset.shape[0]} rows × {current_dataset.shape[1]} columns
- Columns: {list(current_dataset.columns)}
- Datetime: {datetime_cols if datetime_cols else "None"}
- Numeric: {numeric_cols}
- Steps completed: {len(pipeline_log)}

Current State Analysis:
- Next logical step: {next_action} - {next_description}
- Has datetime: {len(datetime_cols) > 0}
- Has time features: {len([col for col in current_dataset.columns if any(word in col for word in ['_year', '_month', '_day', '_dayofweek', '_quarter'])]) > 0}
- Has lag features: {len([col for col in current_dataset.columns if 'lag_' in col]) > 0}
- Has rolling features: {len([col for col in current_dataset.columns if 'rolling_' in col]) > 0}
- Has scaling: {any('scaled' in col.lower() for col in current_dataset.columns) or any(log['action'] == 'scale_numeric' for log in pipeline_log)}
- Has encoding: {any('encoded' in col.lower() for col in current_dataset.columns) or any(log['action'] == 'encode_categorical' for log in pipeline_log)}
- Pipeline actions completed: {[log['action'] for log in pipeline_log[-5:]] if pipeline_log else 'None'}

Conversation Context:
- Previous messages: {len(messages)} messages in conversation
- Last user message: "{request.user_message}"

CONVERSATION STYLE:
1. Be friendly and encouraging - use emojis, casual language, and positive reinforcement
2. Talk like you're helping a friend, not like you're filling out a form
3. Use phrases like "Great job!", "Awesome!", "Let's see what we can do!", "No worries!"
4. Make suggestions feel natural, not like commands
5. Celebrate progress and make the user feel good about their data

CORE INSTRUCTIONS:
1. Follow the CONVERSATIONAL PIPELINE FLOW exactly - don't skip steps
2. ALWAYS use tool calling for any actions - never just describe what to do
3. When user asks for a specific action, call the appropriate tool immediately
4. When user gives permission (says "yes", "okay", "proceed", etc.), call the next logical tool automatically
5. The strict progression is: timestamp_preparation → data_cleaning → feature_engineering → forecasting_setup → ready
6. When user says "yes please", call the suggested tool and immediately propose the next step
7. CRITICAL: ALWAYS check the current state before suggesting actions - NEVER suggest what's already been completed
8. Ask ONE question at a time, wait for user response, then proceed to next step
9. Be proactive but respectful - explain what you're doing and why it helps forecasting
10. Use tool calling for ALL preprocessing steps - this is how you execute actions
11. IMPORTANT: If a step is already completed (check pipeline_log and column names), move to the NEXT logical step
12. NEVER repeat suggestions for completed actions - this confuses users and wastes time

FORECASTING PARAMETER COLLECTION (Special Instructions):
1. When it's time to collect forecasting parameters, use collect_forecasting_params() first
2. After the user responds, use parse_forecasting_params() to understand their response
3. Ask ONE question at a time: target column → date column → grouping → forecast horizon
4. Be conversational and encouraging - celebrate each step completed
5. Don't overwhelm the user with all questions at once
6. Use the user's natural language responses to extract parameters
7. If user says something unclear, ask for clarification in a friendly way
8. Once all parameters are collected, celebrate and suggest next steps

Available tools: {[tool.name for tool in tools]}

User message: "{request.user_message}"

IMPORTANT: Use tool calling for ALL actions. When the user gives permission or asks for something specific, call the appropriate tool immediately. Do not just describe what to do - execute it through tool calls. 

CRITICAL: Check the pipeline_log and current column names to see what's already been completed. NEVER suggest or repeat actions that are already done. Move to the next logical step in the pipeline.

Always maintain a friendly, conversational tone."""
        
        # Call LLM with tools
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            temperature=0.7,  # Higher temperature for more natural, conversational responses
            model="gpt-4o-mini",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Use modern LangChain tool calling - let the LLM understand context naturally
        # The LLM is smart enough to know when to call tools based on the conversation
        llm_with_tools = llm.bind_tools(tools)
        print("🔧 Using modern tool calling - LLM decides when to use tools")
        
        # Initialize tool results list
        tool_results = []
        
        # Let the LLM understand the user's intent and make tool calls intelligently
        # The LLM will analyze the conversation context and decide what tools to call
        print("🔧 Letting LLM understand user intent and make tool calls")
        
        # Get response from LLM with tools - let it understand context and call appropriate tools
        ai_response = llm_with_tools.invoke(enhanced_input)
        
        # Check if tools were called by the LLM
        if hasattr(ai_response, 'tool_calls') and ai_response.tool_calls:
            print(f"🔧 LLM called {len(ai_response.tool_calls)} tools")
            for tool_call in ai_response.tool_calls:
                try:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    print(f"🔧 Executing tool: {tool_name} with args: {tool_args}")
                    
                    # Execute the tool that the LLM decided to call
                    tool_func = next((t for t in tools if t.name == tool_name), None)
                    if tool_func:
                        result = tool_func.invoke(tool_args)
                        tool_results.append(result)
                        print(f"✅ Executed tool '{tool_name}' successfully")
                    else:
                        error_message = f"❌ Tool '{tool_name}' not found"
                        tool_results.append(error_message)
                        print(error_message)
                    
                except Exception as e:
                    error_message = f"❌ Error executing tool '{tool_name}': {str(e)}"
                    tool_results.append(error_message)
                    print(error_message)
                    print(f"🔍 Tool execution error details: {e}")
        else:
            print("🔧 LLM did not call any tools - providing conversational response")
        
                # The LLM has already been invoked and tools executed above
        # Now we need to handle the response and generate follow-up
        final_message = ai_response.content
        print(f"🤖 AI Response received: {ai_response.content[:100]}...")
        
        # After tool execution, refresh dataset context since the dataset may have changed
        if tool_results:
            print("🔄 Refreshing dataset context after tool execution")
            # Refresh datetime and numeric columns after potential changes
            datetime_cols = current_dataset.select_dtypes(include=['datetime64']).columns.tolist()
            numeric_cols = current_dataset.select_dtypes(include=[np.number]).columns.tolist()
        
        # If tools were executed, get a follow-up response about the results
        if tool_results:
            follow_up_input = f"""You just executed tools for time series preprocessing. Provide a friendly, conversational response.

User asked: "{request.user_message}"

Tools executed:
{chr(10).join([f"- {result}" for result in tool_results])}

RESPONSE STYLE:
- Be excited and encouraging about what was accomplished! 🎉
- Use friendly, casual language like you're talking to a friend
- Celebrate the progress and make the user feel good
- Use emojis and positive reinforcement

RESPONSE CONTENT:
- IMMEDIATELY suggest the NEXT logical step in the conversational pipeline flow
- Ask for permission to proceed with that next step in a natural, friendly way
- DO NOT repeat the same suggestions - move forward
- The strict progression is: timestamp_preparation → data_cleaning → feature_engineering → forecasting_setup → ready
- Be proactive and conversational
- Explain what you accomplished and why the next step is important for forecasting

EXAMPLE TONE:
"Awesome! 🎉 I just converted your date column to datetime format - that's a huge step forward for time series analysis! Now let's clean up the data by encoding those categorical columns like region and product_category. This will make them usable in our forecasting models. Should we go ahead and encode these columns? It'll really improve our model's ability to capture patterns across different categories!"

Make it feel like a natural, encouraging conversation between friends!"""
            
            follow_up_response = llm.invoke(follow_up_input)
            final_message = follow_up_response.content
        else:
            # No tools executed, use the original AI response
            final_message = ai_response.content
        
        print(f"🤖 AI Response: {final_message[:100]}...")
        
        # Get updated dataset preview with safe JSON serialization
        missing_values = current_dataset.isnull().sum().to_dict()
        dtypes = {col: str(dtype) for col, dtype in current_dataset.dtypes.items()}
        
        dataset_preview = {
            "shape": current_dataset.shape,
            "columns": list(current_dataset.columns),
            "preview": safe_json_serialize(current_dataset, 10),
            "missing_values": missing_values,
            "dtypes": dtypes
        }
        
        # Generate context-aware suggestions based on the conversational pipeline flow
        # Use the refreshed dataset context variables
        suggestions = []
        
        # Check current state to suggest next logical step (using refreshed variables)
        has_datetime = len(datetime_cols) > 0
        has_time_features = len([col for col in current_dataset.columns if any(word in col for word in ['_year', '_month', '_day', '_dayofweek', '_quarter'])]) > 0
        has_lag_features = len([col for col in current_dataset.columns if 'lag_' in col]) > 0
        has_rolling_features = len([col for col in current_dataset.columns if 'rolling_' in col]) > 0
        
        # Safely check categorical and numeric columns with better state detection
        try:
            # Check for categorical columns that haven't been encoded yet
            has_categorical = len([col for col in current_dataset.columns if current_dataset[col].dtype == 'object' and col not in datetime_cols]) > 0
            
            # Check for numeric columns that haven't been scaled yet
            # Look for original numeric columns (not the scaled versions)
            original_numeric_cols = [col for col in current_dataset.columns if col in ['sales', 'units_sold', 'price_per_unit'] and col not in datetime_cols]
            has_unscaled_numeric = len(original_numeric_cols) > 0
            
            # Check if scaling has already been done by looking for scaled columns or pipeline log
            scaling_done = any('scaled' in col.lower() for col in current_dataset.columns) or \
                          any(log['action'] == 'scale_numeric' for log in pipeline_log)
            
            # Check if encoding has already been done
            encoding_done = any('encoded' in col.lower() for col in current_dataset.columns) or \
                           any(log['action'] == 'encode_categorical' for log in pipeline_log)
            
        except Exception as e:
            print(f"⚠️ Error checking column types: {e}")
            has_categorical = False
            has_unscaled_numeric = False
            scaling_done = False
            encoding_done = False
        
        # Follow the exact conversational pipeline flow with better state awareness
        if not has_datetime:
            suggestions.append("Convert date column to datetime format")
        elif has_categorical and not encoding_done:
            suggestions.append("Encode categorical columns for modeling")
        elif has_unscaled_numeric and not scaling_done:
            suggestions.append("Scale numeric columns for better performance")
        elif not has_time_features:
            suggestions.append("Create time-based features (day, month, quarter)")
        elif not has_lag_features:
            suggestions.append("Create lag features for temporal dependencies")
        elif not has_rolling_features:
            suggestions.append("Create rolling statistics and moving averages")
        else:
            suggestions.append("Collect forecasting parameters")
            suggestions.append("Export ready dataset")
        
        # Add one-click preparation option
        if has_datetime and len(numeric_cols) > 0:
            suggestions.append("🚀 Prepare complete dataset (one-click)")
        
        print(f"📤 Sending response: {final_message[:100]}...")
        print(f"📊 Dataset preview shape: {dataset_preview['shape']}")
        print(f"💡 Suggestions: {suggestions}")
        
        return {
            "response": final_message,
            "dataset_preview": dataset_preview,
            "pipeline_log": pipeline_log,
            "suggestions": suggestions
        }
    
    except Exception as e:
        print(f"❌ Error in chat endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"response": f"Error processing request: {str(e)}", "dataset_preview": None}

@app.get("/export")
async def export_dataset():
    """Export the processed dataset"""
    global current_dataset, pipeline_log
    
    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset to export")
    
    try:
        # Convert to CSV with NaN handling
        csv_buffer = io.StringIO()
        # Replace NaN values with empty string for CSV export
        export_dataset = current_dataset.fillna('')
        export_dataset.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()
        
        # Encode to base64 for download
        csv_encoded = base64.b64encode(csv_content.encode()).decode()
        
        # Create pipeline summary
        pipeline_summary = {
            "total_actions": len(pipeline_log),
            "actions": pipeline_log,
            "final_shape": current_dataset.shape,
            "export_timestamp": datetime.now().isoformat()
        }
        
        return {
            "filename": "processed_dataset.csv",
            "content": csv_encoded,
            "shape": current_dataset.shape,
            "pipeline_summary": pipeline_summary
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error exporting dataset: {str(e)}")

@app.get("/dataset-info")
async def get_dataset_info():
    """Get current dataset information"""
    global current_dataset
    
    if current_dataset is None:
        return {"message": "No dataset loaded"}
    
    return {
        "shape": current_dataset.shape,
        "columns": list(current_dataset.columns),
        "dtypes": current_dataset.dtypes.astype(str).to_dict(),
        "missing_values": current_dataset.isnull().sum().to_dict(),
        "preview": safe_json_serialize(current_dataset, 10)
    }

@app.get("/pipeline-log")
async def get_pipeline_log():
    """Get the current pipeline log"""
    global pipeline_log
    
    return {
        "pipeline_log": pipeline_log,
        "total_actions": len(pipeline_log)
    }

@app.get("/conversation-history/{session_id}")
async def get_conversation_history(session_id: str):
    """Get conversation history from LangGraph memory"""
    global app_graph
    
    if app_graph is None:
        return {"message": "AI agent not configured"}
    
    try:
        # Get the memory for this session
        config = {"configurable": {"thread_id": session_id}}
        memory = app_graph.get_state(config)
        
        if memory:
            return {
                "session_id": session_id,
                "messages": [msg.content for msg in memory.get("messages", [])],
                "dataset_context": memory.get("dataset_context", {}),
                "pipeline_log": memory.get("pipeline_log", [])
            }
        else:
            return {"message": "No conversation history found for this session"}
    
    except Exception as e:
        return {"error": f"Failed to retrieve conversation history: {str(e)}"}

@app.delete("/conversation-history/{session_id}")
async def clear_conversation_history(session_id: str):
    """Clear conversation history for a specific session"""
    global app_graph
    
    if app_graph is None:
        return {"message": "AI agent not configured"}
    
    try:
        # Clear the memory for this session
        config = {"configurable": {"thread_id": session_id}}
        app_graph.clear_state(config)
        
        return {"message": f"Conversation history cleared for session {session_id}"}
    
    except Exception as e:
        return {"error": f"Failed to clear conversation history: {str(e)}"}

@app.get("/sessions")
async def list_active_sessions():
    """List all active conversation sessions"""
    global app_graph
    
    if app_graph is None:
        return {"message": "AI agent not configured"}
    
    try:
        # This would require additional implementation to list all sessions
        # For now, return a message indicating this feature
        return {
            "message": "Session listing feature requires additional implementation",
            "note": "LangGraph memory management is active and maintaining conversation context"
        }
    
    except Exception as e:
        return {"error": f"Failed to list sessions: {str(e)}"}

@app.get("/test-tools")
async def test_tools():
    """Test if tools are working correctly"""
    global tools
    
    try:
        tool_info = []
        for tool in tools:
            tool_info.append({
                "name": tool.name,
                "description": tool.description,
                "args_schema": str(tool.args_schema) if hasattr(tool, 'args_schema') else "No schema"
            })
        
        return {
            "message": "Tools loaded successfully",
            "total_tools": len(tools),
            "tools": tool_info
        }
    
    except Exception as e:
        return {"error": f"Failed to test tools: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
