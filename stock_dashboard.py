import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor
)
from sklearn.linear_model import (
    LogisticRegression, LinearRegression,
    Ridge, Lasso, ElasticNet
)
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from scipy import stats
import pickle
import io
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="📈 Stock Market Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #00d4aa 0%, #0099cc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #00d4aa 0%, #0099cc 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .section-header {
        font-size: 2rem;
        font-weight: bold;
        color: #2c3e50;
        margin: 2rem 0 1rem 0;
        border-bottom: 3px solid #00d4aa;
        padding-bottom: 0.5rem;
    }
    
    .info-box {
        background-color: #f8f9fa;
        border-left: 4px solid #00d4aa;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    
    .stSelectbox, .stTextInput, .stNumberInput {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Load and preprocess data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("stock_data.csv")
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Data preprocessing function
def preprocess_data(df):
    if df is None:
        return None
    
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Handle missing values
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    df_processed[numeric_columns] = df_processed[numeric_columns].fillna(df_processed[numeric_columns].mean())
    
    # Add technical indicators
    df_processed['Price_Change'] = df_processed['Close'] - df_processed['Open']
    df_processed['Price_Change_Pct'] = (df_processed['Price_Change'] / df_processed['Open']) * 100
    df_processed['High_Low_Range'] = df_processed['High'] - df_processed['Low']
    df_processed['Volume_Price_Ratio'] = df_processed['Volume'] / df_processed['Close']
    
    # Add volatility indicators
    df_processed['Volatility'] = df_processed['High_Low_Range'] / df_processed['Close']
    
    # Add trend indicators
    df_processed['Trend'] = np.where(df_processed['Close'] > df_processed['Open'], 'Bullish', 'Bearish')
    
    return df_processed

# Main function
def main():
    # Header
    st.markdown('<h1 class="main-header">📈 Stock Market Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    
    # Load data
    with st.spinner("Loading stock data..."):
        df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check if the stock_data.csv file is in the correct location.")
        return
    
    # Preprocess data
    with st.spinner("Preprocessing stock data..."):
        df_processed = preprocess_data(df)
    
    if df_processed is None:
        st.error("Failed to preprocess data.")
        return
    
    # Sidebar filters
    st.sidebar.subheader("📋 Filters")
    
    # Target filter
    targets = ['All'] + list(df_processed['Target'].unique())
    selected_target = st.sidebar.selectbox("Select Target", targets)
    
    # RSI filter
    rsi_min, rsi_max = st.sidebar.slider(
        "RSI Range",
        min_value=float(df_processed['RSI'].min()),
        max_value=float(df_processed['RSI'].max()),
        value=(float(df_processed['RSI'].min()), float(df_processed['RSI'].max()))
    )
    
    # Volume filter
    volume_min, volume_max = st.sidebar.slider(
        "Volume Range",
        min_value=float(df_processed['Volume'].min()),
        max_value=float(df_processed['Volume'].max()),
        value=(float(df_processed['Volume'].min()), float(df_processed['Volume'].max()))
    )
    
    # Apply filters
    filtered_df = df_processed.copy()
    if selected_target != 'All':
        filtered_df = filtered_df[filtered_df['Target'] == selected_target]
    filtered_df = filtered_df[
        (filtered_df['RSI'] >= rsi_min) & (filtered_df['RSI'] <= rsi_max) &
        (filtered_df['Volume'] >= volume_min) & (filtered_df['Volume'] <= volume_max)
    ]
    
    # Main content with dropdowns
    st.markdown('<h2 class="section-header">📊 Dashboard Sections</h2>', unsafe_allow_html=True)
    
    # Data Exploration Section
    with st.expander("📊 Stock Data Exploration", expanded=True):
        st.markdown('<h2 class="section-header">📊 Stock Data Exploration</h2>', unsafe_allow_html=True)
        
        # Dataset overview
        st.subheader("📋 Dataset Overview")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info(f"**Total Records:** {len(filtered_df):,}")
            st.info(f"**Total Features:** {len(filtered_df.columns)}")
            st.info(f"**Target Distribution:** {len(filtered_df['Target'].unique())} classes")
        
        with col2:
            st.info(f"**Bullish Days:** {len(filtered_df[filtered_df['Trend'] == 'Bullish'])}")
            st.info(f"**Bearish Days:** {len(filtered_df[filtered_df['Trend'] == 'Bearish'])}")
            st.info(f"**Avg Price Change:** {filtered_df['Price_Change_Pct'].mean():.2f}%")
        
        with col3:
            st.info(f"**Missing Values:** {filtered_df.isnull().sum().sum()}")
            st.info(f"**Memory Usage:** {filtered_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            st.info(f"**Avg Volume:** {filtered_df['Volume'].mean():.4f}")
        
        # Data structure
        st.subheader("🏗️ Data Structure")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Data Types:**")
            dtype_df = pd.DataFrame({
                'Column': filtered_df.dtypes.index,
                'Data Type': filtered_df.dtypes.values.astype(str)
            })
            st.dataframe(dtype_df, use_container_width=True)
        
        with col2:
            st.write("**Sample Data:**")
            st.dataframe(filtered_df.head(10), use_container_width=True)
        
        # Column descriptions
        st.subheader("📝 Feature Descriptions")
        
        column_descriptions = {
            'Open': 'Opening price of the stock',
            'Close': 'Closing price of the stock',
            'High': 'Highest price during the trading period',
            'Low': 'Lowest price during the trading period',
            'Volume': 'Trading volume (number of shares traded)',
            'RSI': 'Relative Strength Index (momentum oscillator)',
            'MACD': 'Moving Average Convergence Divergence',
            'Bollinger_Upper': 'Upper Bollinger Band',
            'Bollinger_Lower': 'Lower Bollinger Band',
            'Sentiment_Score': 'Market sentiment indicator',
            'GDP_Growth': 'Economic growth indicator',
            'Inflation_Rate': 'Inflation rate indicator',
            'Target': 'Target variable (0 or 1)',
            'Price_Change': 'Difference between Close and Open prices',
            'Price_Change_Pct': 'Percentage change in price',
            'High_Low_Range': 'Range between High and Low prices',
            'Volume_Price_Ratio': 'Ratio of Volume to Close price',
            'Volatility': 'Price volatility measure',
            'Trend': 'Price trend direction (Bullish/Bearish)'
        }
        
        desc_df = pd.DataFrame(list(column_descriptions.items()), columns=['Feature', 'Description'])
        st.dataframe(desc_df, use_container_width=True)
    
    # Overview Dashboard Section
    with st.expander("📈 Market Overview", expanded=False):
        st.markdown('<h2 class="section-header">📈 Market Overview</h2>', unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Records</h3>
                <h2>{len(filtered_df):,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_price_change = filtered_df['Price_Change_Pct'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Price Change</h3>
                <h2>{avg_price_change:.2f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_volume = filtered_df['Volume'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Volume</h3>
                <h2>{avg_volume:.4f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            avg_volatility = filtered_df['Volatility'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg Volatility</h3>
                <h2>{avg_volatility:.4f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Additional metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            bullish_days = len(filtered_df[filtered_df['Trend'] == 'Bullish'])
            st.metric("Bullish Days", f"{bullish_days:,}")
        
        with col2:
            bearish_days = len(filtered_df[filtered_df['Trend'] == 'Bearish'])
            st.metric("Bearish Days", f"{bearish_days:,}")
        
        with col3:
            avg_rsi = filtered_df['RSI'].mean()
            st.metric("Avg RSI", f"{avg_rsi:.2f}")
        
        with col4:
            avg_sentiment = filtered_df['Sentiment_Score'].mean()
            st.metric("Avg Sentiment", f"{avg_sentiment:.3f}")
        
        # Market distribution
        st.markdown('<h3 class="section-header">📋 Market Distribution</h3>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Target Distribution")
            target_counts = filtered_df['Target'].value_counts()
            fig_target_pie = px.pie(
                values=target_counts.values,
                names=target_counts.index,
                title="Target Class Distribution",
                color_discrete_sequence=px.colors.qualitative.Set1
            )
            st.plotly_chart(fig_target_pie, use_container_width=True)
        
        with col2:
            st.subheader("Trend Distribution")
            trend_counts = filtered_df['Trend'].value_counts()
            fig_trend_pie = px.pie(
                values=trend_counts.values,
                names=trend_counts.index,
                title="Market Trend Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig_trend_pie, use_container_width=True)
    
    # EDA Section
    with st.expander("🔍 Exploratory Data Analysis", expanded=False):
        st.markdown('<h2 class="section-header">🔍 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        # Distribution analysis
        st.subheader("📊 Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Price change distribution
            fig_price_change = px.histogram(
                filtered_df, 
                x='Price_Change_Pct', 
                nbins=30,
                title="Price Change Percentage Distribution",
                color_discrete_sequence=['#00d4aa'],
                marginal='box'
            )
            fig_price_change.update_layout(showlegend=False)
            st.plotly_chart(fig_price_change, use_container_width=True)
        
        with col2:
            # RSI distribution
            fig_rsi = px.histogram(
                filtered_df, 
                x='RSI', 
                nbins=30,
                title="RSI Distribution",
                color_discrete_sequence=['#0099cc'],
                marginal='box'
            )
            fig_rsi.update_layout(showlegend=False)
            st.plotly_chart(fig_rsi, use_container_width=True)
        
        # Correlation analysis
        st.subheader("🔗 Correlation Analysis")
        
        # Select numeric columns for correlation
        numeric_cols = ['Open', 'Close', 'High', 'Low', 'Volume', 'RSI', 'MACD', 
                       'Bollinger_Upper', 'Bollinger_Lower', 'Sentiment_Score', 
                       'GDP_Growth', 'Inflation_Rate', 'Price_Change_Pct', 
                       'High_Low_Range', 'Volume_Price_Ratio', 'Volatility']
        
        # Filter columns that exist in the dataset
        available_cols = [col for col in numeric_cols if col in filtered_df.columns]
        correlation_matrix = filtered_df[available_cols].corr()
        
        # Create correlation heatmap
        fig_corr = px.imshow(
            correlation_matrix,
            title="Stock Features Correlation Matrix",
            color_continuous_scale='RdBu_r',
            aspect='auto',
            text_auto=True,
            width=800,
            height=600
        )
        
        fig_corr.update_layout(
            title_x=0.5,
            title_font_size=20,
            xaxis_title="Features",
            yaxis_title="Features",
            font=dict(size=10)
        )
        
        fig_corr.update_coloraxes(
            colorbar_title="Correlation Coefficient",
            colorbar_len=0.8
        )
        
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Top correlations
        st.subheader("🔝 Top Correlations")
        
        corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_pairs.append((
                    correlation_matrix.columns[i],
                    correlation_matrix.columns[j],
                    correlation_matrix.iloc[i, j]
                ))
        
        corr_df = pd.DataFrame(corr_pairs, columns=['Feature 1', 'Feature 2', 'Correlation'])
        corr_df = corr_df.sort_values('Correlation', key=abs, ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Strongest Positive Correlations:**")
            positive_corr = corr_df[corr_df['Correlation'] > 0.5].head(5)
            st.dataframe(positive_corr, use_container_width=True)
        
        with col2:
            st.write("**Strongest Negative Correlations:**")
            negative_corr = corr_df[corr_df['Correlation'] < -0.5].head(5)
            st.dataframe(negative_corr, use_container_width=True)
    
    # Visualizations Section
    with st.expander("📊 Market Visualizations", expanded=False):
        st.markdown('<h2 class="section-header">📊 Market Visualizations</h2>', unsafe_allow_html=True)
        
        # Price analysis
        st.subheader("💰 Price Analysis")
        
        # Sample of price data for visualization
        sample_size = min(100, len(filtered_df))
        sample_df = filtered_df.sample(n=sample_size).sort_index()
        
        fig_price = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Open vs Close Prices', 'High vs Low Prices', 
                          'Price Change Distribution', 'Volume vs Price'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Open vs Close
        fig_price.add_trace(
            go.Scatter(x=sample_df['Open'], y=sample_df['Close'], 
                      mode='markers', name='Open vs Close', 
                      marker=dict(color='#00d4aa', size=6)),
            row=1, col=1
        )
        
        # High vs Low
        fig_price.add_trace(
            go.Scatter(x=sample_df['High'], y=sample_df['Low'], 
                      mode='markers', name='High vs Low', 
                      marker=dict(color='#0099cc', size=6)),
            row=1, col=2
        )
        
        # Price Change
        fig_price.add_trace(
            go.Histogram(x=sample_df['Price_Change_Pct'], name='Price Change %',
                        marker_color='#ff6b6b'),
            row=2, col=1
        )
        
        # Volume vs Price
        fig_price.add_trace(
            go.Scatter(x=sample_df['Volume'], y=sample_df['Close'], 
                      mode='markers', name='Volume vs Close',
                      marker=dict(color='#4ecdc4', size=6)),
            row=2, col=2
        )
        
        fig_price.update_layout(height=600, showlegend=False, title_text="Price Analysis")
        st.plotly_chart(fig_price, use_container_width=True)
        
        # Technical indicators
        st.subheader("📈 Technical Indicators")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # RSI distribution by target
            fig_rsi_target = px.box(
                filtered_df,
                x='Target',
                y='RSI',
                title="RSI Distribution by Target",
                color='Target',
                color_discrete_sequence=px.colors.qualitative.Set1
            )
            st.plotly_chart(fig_rsi_target, use_container_width=True)
        
        with col2:
            # MACD distribution by target
            fig_macd_target = px.box(
                filtered_df,
                x='Target',
                y='MACD',
                title="MACD Distribution by Target",
                color='Target',
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            st.plotly_chart(fig_macd_target, use_container_width=True)
        
        # Interactive analysis
        st.subheader("🎯 Interactive Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_axis = st.selectbox("Select X-axis", ['RSI', 'MACD', 'Volume', 'Sentiment_Score', 'GDP_Growth', 'Inflation_Rate'])
        
        with col2:
            y_axis = st.selectbox("Select Y-axis", ['Price_Change_Pct', 'Volatility', 'Volume_Price_Ratio', 'High_Low_Range'])
        
        with col3:
            color_by = st.selectbox("Color by", ['Target', 'Trend'])
        
        fig_scatter = px.scatter(
            filtered_df,
            x=x_axis,
            y=y_axis,
            color=color_by,
            hover_data=['Open', 'Close', 'Volume'],
            title=f"{x_axis} vs {y_axis}",
            color_discrete_sequence=px.colors.qualitative.Set3,
            size='Volume',
            size_max=20
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # ML Models Section
    with st.expander("🤖 Stock Prediction Models", expanded=False):
        st.markdown('<h2 class="section-header">🤖 Stock Prediction Models</h2>', unsafe_allow_html=True)
        
        # Model selection
        st.subheader("🎯 Model Configuration")
        
        # Add helpful information
        st.info("💡 **Tip**: For best results, use 'All' filters or select filters that include diverse data. Very specific filters may result in insufficient data for training.")
        
        # Show current data info
        st.write(f"**Current filtered dataset size:** {len(filtered_df)} records")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_type = st.selectbox(
                "Select Model Type",
                ["Classification", "Regression"],
                help="Classification: Predict stock direction (0/1), Regression: Predict price change"
            )
        
        with col2:
            if model_type == "Classification":
                target_col = st.selectbox("Select Target Variable", ['Target'])
            else:
                target_col = st.selectbox("Select Target Variable", ['Price_Change_Pct', 'Volatility', 'Volume_Price_Ratio'])
        
        # Show target variable information after selection
        st.write(f"**Selected target variable:** {target_col}")
        
        if model_type == "Classification":
            target_counts = filtered_df[target_col].value_counts()
            st.write(f"**Target variable '{target_col}' distribution:**")
            st.dataframe(target_counts, use_container_width=True)
        else:
            st.write(f"**Target variable '{target_col}' statistics:**")
            st.write(f"Mean: {filtered_df[target_col].mean():.4f}, Std: {filtered_df[target_col].std():.4f}")
            st.write(f"Min: {filtered_df[target_col].min():.4f}, Max: {filtered_df[target_col].max():.4f}")
        
        # Feature engineering
        st.subheader("🔧 Feature Engineering")
        
        # Prepare features
        feature_cols = ['Open', 'Close', 'High', 'Low', 'Volume', 'RSI', 'MACD', 
                       'Bollinger_Upper', 'Bollinger_Lower', 'Sentiment_Score', 
                       'GDP_Growth', 'Inflation_Rate', 'Price_Change_Pct', 
                       'High_Low_Range', 'Volume_Price_Ratio', 'Volatility']
        
        # Filter columns that exist in the dataset
        available_features = [col for col in feature_cols if col in filtered_df.columns and col != target_col]
        
        X = filtered_df[available_features].copy()
        y = filtered_df[target_col]
        
        # Remove rows with missing values
        mask = ~(X.isnull().any(axis=1) | pd.isnull(y))
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            st.error("No valid data for modeling after removing missing values.")
            return
        
        # Check for classification issues
        if model_type == "Classification":
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                st.error(f"❌ Classification requires at least 2 classes. Found only {len(unique_classes)} class(es) in {target_col}.")
                st.info("💡 Try selecting different filters or a different target variable.")
                return
            
            # Check if any class has too few samples
            class_counts = np.bincount(y)
            min_samples = min(class_counts)
            if min_samples < 10:
                st.warning(f"⚠️ Some classes have very few samples (minimum: {min_samples}). This may affect model performance.")
        
        # Check for regression issues
        else:
            if len(y) < 10:
                st.error("❌ Regression requires at least 10 samples. Found only {len(y)} samples.")
                st.info("💡 Try selecting different filters or a different target variable.")
                return
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Model training
        st.subheader("🚀 Model Training")
        
        if model_type == "Classification":
            # Classification models
            models = {
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(random_state=42),
                'AdaBoost': AdaBoostClassifier(random_state=42),
                'Support Vector Machine': SVC(random_state=42, probability=True),
                'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
                'Decision Tree': DecisionTreeClassifier(random_state=42)
            }
            
            results = {}
            
            for name, model in models.items():
                with st.spinner(f"Training {name}..."):
                    try:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                        accuracy = accuracy_score(y_test, y_pred)
                        precision = precision_score(y_test, y_pred, average='weighted')
                        recall = recall_score(y_test, y_pred, average='weighted')
                        f1 = f1_score(y_test, y_pred, average='weighted')
                        
                        results[name] = {
                            'model': model,
                            'accuracy': accuracy,
                            'precision': precision,
                            'recall': recall,
                            'f1': f1,
                            'predictions': y_pred
                        }
                        
                        # Save to session state for export
                        if 'trained_models' not in st.session_state:
                            st.session_state.trained_models = {}
                        st.session_state.trained_models[name] = results[name]
                        
                    except Exception as e:
                        st.error(f"❌ Error training {name}: {str(e)}")
                        if "SVC" in name:
                            st.info(f"💡 SVM models might fail with large datasets or certain data types. Try using fewer features or different data.")
                        elif "K-Nearest Neighbors" in name:
                            st.info(f"💡 KNN might fail with certain data distributions or scaling issues.")
                        else:
                            st.info(f"💡 This might be due to insufficient data, class imbalance, or data type issues. Try adjusting your filters.")
                        continue
            
            # Display results
            if not results:
                st.error("❌ No models were successfully trained. Please check your data and filters.")
                return
                
            st.subheader("📊 Classification Results")
            
            # Model comparison table
            st.subheader("🏆 Model Comparison")
            comparison_data = []
            for name, result in results.items():
                comparison_data.append({
                    'Model': name,
                    'Accuracy': f"{result['accuracy']:.4f}",
                    'Precision': f"{result['precision']:.4f}",
                    'Recall': f"{result['recall']:.4f}",
                    'F1-Score': f"{result['f1']:.4f}",
                    'Status': '✅ Trained Successfully'
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Accuracy comparison
                accuracies = {name: result['accuracy'] for name, result in results.items()}
                fig_acc = px.bar(
                    x=list(accuracies.keys()),
                    y=list(accuracies.values()),
                    title="Model Accuracy Comparison",
                    color=list(accuracies.values()),
                    color_continuous_scale='Viridis',
                    text=list(accuracies.values())
                )
                fig_acc.update_traces(texttemplate='%{text:.3f}', textposition='outside')
                fig_acc.update_layout(yaxis_title="Accuracy")
                st.plotly_chart(fig_acc, use_container_width=True)
            
            with col2:
                # Best model details
                best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
                best_model = results[best_model_name]
                
                st.markdown(f"**Best Model:** {best_model_name}")
                st.markdown(f"**Accuracy:** {best_model['accuracy']:.4f}")
                st.markdown(f"**Precision:** {best_model['precision']:.4f}")
                st.markdown(f"**Recall:** {best_model['recall']:.4f}")
                st.markdown(f"**F1-Score:** {best_model['f1']:.4f}")
                
                # Feature importance for tree-based models
                if 'Forest' in best_model_name or 'Tree' in best_model_name or 'Boosting' in best_model_name:
                    feature_importance = pd.DataFrame({
                        'Feature': X.columns,
                        'Importance': best_model['model'].feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig_importance = px.bar(
                        feature_importance.head(10),
                        x='Importance',
                        y='Feature',
                        orientation='h',
                        title="Top 10 Feature Importance",
                        color='Importance',
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
            
            # Confusion matrix for best model
            st.subheader("📈 Confusion Matrix")
            
            cm = confusion_matrix(y_test, best_model['predictions'])
            
            # Create confusion matrix heatmap
            fig_cm = ff.create_annotated_heatmap(
                cm,
                x=[f'Predicted {i}' for i in range(len(cm))],
                y=[f'Actual {i}' for i in range(len(cm))],
                colorscale='Blues',
                showscale=True
            )
            fig_cm.update_layout(title="Confusion Matrix")
            st.plotly_chart(fig_cm, use_container_width=True)
        
        else:
            # Regression models
            models = {
                'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(random_state=42),
                'AdaBoost': AdaBoostRegressor(random_state=42),
                'Support Vector Regression': SVR(),
                'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
                'Decision Tree': DecisionTreeRegressor(random_state=42),
                'Ridge Regression': Ridge(random_state=42),
                'Lasso Regression': Lasso(random_state=42),
                'Elastic Net': ElasticNet(random_state=42)
            }
            
            results = {}
            
            for name, model in models.items():
                with st.spinner(f"Training {name}..."):
                    try:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                        mse = mean_squared_error(y_test, y_pred)
                        r2 = r2_score(y_test, y_pred)
                        
                        results[name] = {
                            'model': model,
                            'mse': mse,
                            'r2': r2,
                            'predictions': y_pred
                        }
                        
                        # Save to session state for export
                        if 'trained_models' not in st.session_state:
                            st.session_state.trained_models = {}
                        st.session_state.trained_models[name] = results[name]
                        
                    except Exception as e:
                        st.error(f"❌ Error training {name}: {str(e)}")
                        if "SVR" in name:
                            st.info(f"💡 SVR might fail with large datasets or certain data types. Try using fewer features or different data.")
                        elif "K-Nearest Neighbors" in name:
                            st.info(f"💡 KNN might fail with certain data distributions or scaling issues.")
                        elif "Ridge" in name or "Lasso" in name or "Elastic" in name:
                            st.info(f"💡 Regularized regression might fail with certain data distributions or scaling issues.")
                        else:
                            st.info(f"💡 This might be due to insufficient data, feature issues, or data type problems. Try adjusting your filters.")
                        continue
            
            # Display results
            if not results:
                st.error("❌ No models were successfully trained. Please check your data and filters.")
                return
                
            st.subheader("📊 Regression Results")
            
            # Model comparison table
            st.subheader("🏆 Model Comparison")
            comparison_data = []
            for name, result in results.items():
                comparison_data.append({
                    'Model': name,
                    'R² Score': f"{result['r2']:.4f}",
                    'MSE': f"{result['mse']:.4f}",
                    'Status': '✅ Trained Successfully'
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # R² comparison
                r2_scores = {name: result['r2'] for name, result in results.items()}
                fig_r2 = px.bar(
                    x=list(r2_scores.keys()),
                    y=list(r2_scores.values()),
                    title="Model R² Score Comparison",
                    color=list(r2_scores.values()),
                    color_continuous_scale='Viridis',
                    text=list(r2_scores.values())
                )
                fig_r2.update_traces(texttemplate='%{text:.3f}', textposition='outside')
                fig_r2.update_layout(yaxis_title="R² Score")
                st.plotly_chart(fig_r2, use_container_width=True)
            
            with col2:
                # Best model details
                best_model_name = max(results.keys(), key=lambda k: results[k]['r2'])
                best_model = results[best_model_name]
                
                st.markdown(f"**Best Model:** {best_model_name}")
                st.markdown(f"**R² Score:** {best_model['r2']:.4f}")
                st.markdown(f"**Mean Squared Error:** {best_model['mse']:.4f}")
            
            # Actual vs Predicted plot
            st.subheader("📈 Actual vs Predicted")
            
            fig_pred = px.scatter(
                x=y_test,
                y=best_model['predictions'],
                title="Actual vs Predicted Values",
                labels={'x': 'Actual', 'y': 'Predicted'}
            )
            
            # Add perfect prediction line
            min_val = min(y_test.min(), best_model['predictions'].min())
            max_val = max(y_test.max(), best_model['predictions'].max())
            fig_pred.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            ))
            
            st.plotly_chart(fig_pred, use_container_width=True)
    
    # Export Section
    with st.expander("📤 Export Data & Models", expanded=False):
        st.markdown('<h2 class="section-header">📤 Export Data & Models</h2>', unsafe_allow_html=True)
        
        # Export cleaned data
        st.subheader("📊 Export Cleaned Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Current Filtered Dataset:**")
            st.write(f"• **Rows:** {len(filtered_df):,}")
            st.write(f"• **Columns:** {len(filtered_df.columns)}")
            st.write(f"• **File Size:** {filtered_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            # Export CSV
            csv_buffer = io.StringIO()
            filtered_df.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()
            
            st.download_button(
                label="📥 Download Cleaned CSV",
                data=csv_data,
                file_name=f"stock_data_cleaned_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                help="Download the cleaned and filtered stock dataset as CSV"
            )
        
        with col2:
            st.write("**Data Summary:**")
            st.write("• Preprocessed and cleaned stock data")
            st.write("• Applied technical indicators")
            st.write("• Handled missing values")
            st.write("• Added derived features")
            
            # Show sample of data to be exported
            st.write("**Sample of data to be exported:**")
            st.dataframe(filtered_df.head(5), use_container_width=True)
        
        # Export trained models
        st.subheader("🤖 Export Trained Models")
        
        # Check if models were trained in this session
        if 'trained_models' not in st.session_state:
            st.session_state.trained_models = {}
        
        if st.session_state.trained_models:
            st.success("✅ Models available for export!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Available Models:**")
                for model_name, model_info in st.session_state.trained_models.items():
                    st.write(f"• **{model_name}**")
                    if 'accuracy' in model_info:
                        st.write(f"  - Accuracy: {model_info['accuracy']:.4f}")
                        st.write(f"  - F1-Score: {model_info['f1']:.4f}")
                    if 'r2' in model_info:
                        st.write(f"  - R² Score: {model_info['r2']:.4f}")
                        st.write(f"  - MSE: {model_info['mse']:.4f}")
            
            with col2:
                # Export all models as pickle
                model_data = pickle.dumps(st.session_state.trained_models)
                
                st.download_button(
                    label="📥 Download All Models (PKL)",
                    data=model_data,
                    file_name=f"stock_models_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pkl",
                    mime="application/octet-stream",
                    help="Download all trained stock prediction models as pickle file"
                )
                
                # Export best model separately
                if st.session_state.trained_models:
                    best_model_name = max(st.session_state.trained_models.keys(), 
                                        key=lambda k: st.session_state.trained_models[k].get('accuracy', st.session_state.trained_models[k].get('r2', 0)))
                    best_model = st.session_state.trained_models[best_model_name]
                    
                    st.write(f"**Best Model:** {best_model_name}")
                    
                    best_model_data = pickle.dumps(best_model)
                    
                    st.download_button(
                        label=f"📥 Download Best Model ({best_model_name})",
                        data=best_model_data,
                        file_name=f"best_stock_model_{best_model_name.replace(' ', '_')}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pkl",
                        mime="application/octet-stream",
                        help=f"Download the best performing stock model: {best_model_name}"
                    )
        else:
            st.info("ℹ️ **No models trained yet.** Train models in the 'Stock Prediction Models' section to export them.")
            st.write("**To export models:**")
            st.write("1. Go to '🤖 Stock Prediction Models' section")
            st.write("2. Select model type and target variable")
            st.write("3. Train the models")
            st.write("4. Return here to export the trained models")
        
        # Export configuration and metadata
        st.subheader("⚙️ Export Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Export configuration as JSON
            config_data = {
                'timestamp': pd.Timestamp.now().isoformat(),
                'filters_applied': {
                    'target': selected_target,
                    'rsi_range': [float(rsi_min), float(rsi_max)],
                    'volume_range': [float(volume_min), float(volume_max)]
                },
                'dataset_info': {
                    'total_rows': int(len(filtered_df)),
                    'total_columns': int(len(filtered_df.columns)),
                    'missing_values': int(filtered_df.isnull().sum().sum()),
                    'memory_usage_mb': float(filtered_df.memory_usage(deep=True).sum() / 1024**2)
                },
                'preprocessing_info': {
                    'technical_indicators_added': True,
                    'missing_values_handled': True,
                    'derived_features_created': True
                }
            }
            
            import json
            config_json = json.dumps(config_data, indent=2)
            
            st.download_button(
                label="📥 Download Configuration (JSON)",
                data=config_json,
                file_name=f"stock_dashboard_config_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                help="Download the current stock dashboard configuration and metadata"
            )
        
        with col2:
            st.write("**Configuration includes:**")
            st.write("• Applied filters")
            st.write("• Dataset statistics")
            st.write("• Technical indicators")
            st.write("• Preprocessing steps")
        
        # Usage instructions
        st.subheader("📖 Usage Instructions")
        
        st.markdown("""
        **How to use exported files:**
        
        **📊 CSV File:**
        ```python
        import pandas as pd
        df = pd.read_csv('stock_data_cleaned.csv')
        ```
        
        **🤖 Model Files:**
        ```python
        import pickle
        
        # Load all models
        with open('stock_models.pkl', 'rb') as f:
            models = pickle.load(f)
        
        # Load best model
        with open('best_stock_model.pkl', 'rb') as f:
            best_model = pickle.load(f)
        
        # Use the model for stock prediction
        predictions = best_model['model'].predict(X_new)
        ```
        
        **⚙️ Configuration:**
        ```python
        import json
        with open('stock_dashboard_config.json', 'r') as f:
            config = json.load(f)
        ```
        """)

if __name__ == "__main__":
    main() 