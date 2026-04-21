import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIG & STYLING
# ============================================================================

st.set_page_config(
    page_title="Commodity Price Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# World Bank Color Palette
COLORS = {
    'primary': '#003087',
    'accent': '#009FDA',
    'green': '#00A651',
    'orange': '#F05A28',
    'yellow': '#FDB714',
    'bg': '#F7F9FC',
    'text': '#1A1A2E'
}

# Custom CSS
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Google+Sans:ital,opsz,wght@0,17..18,400..700;1,17..18,400..700&display=swap" rel="stylesheet">

<style>
    * {
        font-family: 'Google Sans', sans-serif !important;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Google Sans', sans-serif !important;
        color: """ + COLORS['primary'] + """;
    }
    .metric-card {
        background: linear-gradient(135deg, """ + COLORS['primary'] + """ 0%, """ + COLORS['accent'] + """ 100%);
        color: white;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        font-family: 'Google Sans', sans-serif !important;
    }
    .metric-value {
        font-size: 28px;
        font-weight: bold;
        margin: 10px 0;
        font-family: 'Google Sans', sans-serif !important;
    }
    .metric-label {
        font-size: 12px;
        opacity: 0.9;
        font-family: 'Google Sans', sans-serif !important;
    }
    .buy-signal {
        background-color: """ + COLORS['green'] + """ !important;
        color: white !important;
        font-family: 'Google Sans', sans-serif !important;
    }
    .sell-signal {
        background-color: """ + COLORS['orange'] + """ !important;
        color: white !important;
        font-family: 'Google Sans', sans-serif !important;
    }
    .hold-signal {
        background-color: #999 !important;
        color: white !important;
        font-family: 'Google Sans', sans-serif !important;
    }
    .sidebar .sidebar-content {
        background-color: """ + COLORS['primary'] + """ !important;
        font-family: 'Google Sans', sans-serif !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING & CACHING
# ============================================================================

@st.cache_data
def load_data():
    """Load commodity price data with preprocessing."""
    df = pd.read_csv('wb_commodity_price_intelligence_1960_2026.csv')

    # Ensure date columns are datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Fill missing values for calculations
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df.dropna(subset=['date', 'commodity_name']).reset_index(drop=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_filtered_data(df, commodities, category, year_range, era, regime, completeness):
    """Apply all sidebar filters to data."""
    filtered = df.copy()

    if commodities:
        filtered = filtered[filtered['commodity_name'].isin(commodities)]
    if category:
        filtered = filtered[filtered['category'].isin(category)]
    if year_range:
        filtered = filtered[(filtered['year'] >= year_range[0]) & (filtered['year'] <= year_range[1])]
    if era:
        filtered = filtered[filtered['era'].isin(era)]
    if regime:
        filtered = filtered[filtered['price_regime_mom'].isin(regime)]
    if completeness:
        filtered = filtered[filtered['row_completeness_pct'] >= completeness]

    return filtered.sort_values('date').reset_index(drop=True)

def create_kpi_card(value, label, delta=None, delta_color='normal'):
    """Create styled KPI card."""
    html = f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    """
    if delta:
        color = '#00A651' if delta_color == 'positive' else '#F05A28'
        html += f'<small style="color: {color}; margin-top: 5px;">{delta}</small>'
    html += '</div>'
    return html

def get_trading_signal(row):
    """Generate BUY/SELL/HOLD signals."""
    if pd.isna(row['price_mom_pct']) or pd.isna(row['price_12m_avg']):
        return 'HOLD'

    price = row['price_nominal_usd']
    mom = row['price_mom_pct']
    avg_12m = row['price_12m_avg']

    if mom < -2 and price < 0.97 * avg_12m:
        return 'BUY'
    elif mom > 3 and price > 1.03 * avg_12m:
        return 'SELL'
    else:
        return 'HOLD'

def prepare_ml_features(df_commodity, test_size=0.2):
    """Prepare features for ML model."""
    df = df_commodity.copy().sort_values('date')

    # Create lags
    for lag in [1, 3, 6, 12]:
        df[f'price_lag_{lag}'] = df['price_nominal_usd'].shift(lag)

    # Rolling statistics
    df['price_rolling_std_12'] = df['price_nominal_usd'].rolling(12).std()
    df['price_rolling_mean_12'] = df['price_nominal_usd'].rolling(12).mean()

    # Encode regime
    regime_map = {'Rising': 1, 'Falling': 0, 'Stable': 0.5, 'Sharp Rise': 2, 'Sharp Fall': -1}
    df['regime_encoded'] = df['price_regime_mom'].map(regime_map).fillna(0.5)

    # Add quarter
    df['quarter_encoded'] = df['quarter'].astype(int) if 'quarter' in df.columns else 0

    # Drop NaN
    df = df.dropna()

    features = ['price_lag_1', 'price_lag_3', 'price_lag_6', 'price_lag_12',
                'price_rolling_std_12', 'price_rolling_mean_12', 'regime_encoded', 'quarter_encoded']

    if len(df) < 50:
        return None, None, None, None

    split_idx = int(len(df) * (1 - test_size))
    X_train, X_test = df[features][:split_idx], df[features][split_idx:]
    y_train, y_test = df['price_nominal_usd'][:split_idx], df['price_nominal_usd'][split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (X_train_scaled, X_test_scaled, y_train, y_test), (X_train, X_test), scaler, df

def train_model(X_train, X_test, y_train, y_test):
    """Train single XGBoost model."""
    model = XGBRegressor(n_estimators=150, random_state=42, max_depth=7,
                         learning_rate=0.05, verbosity=0)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return model, predictions

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {'MAE': mae, 'RMSE': rmse, 'R²': r2, 'MAPE': mape}

# ============================================================================
# SIDEBAR FILTERS
# ============================================================================

st.sidebar.markdown(f"<h2 style='color: white;'>⚙️ Filters</h2>", unsafe_allow_html=True)

df = load_data()

# Commodity selector
commodities = st.sidebar.multiselect(
    'Commodities',
    sorted(df['commodity_name'].unique()),
    default=['GOLD', 'OIL_BRENT', 'COPPER'] if 'GOLD' in df['commodity_name'].values else sorted(df['commodity_name'].unique())[:3]
)

# Category filter
categories = st.sidebar.multiselect(
    'Categories',
    sorted(df['category'].dropna().unique()),
    default=None
)

# Year range
year_range = st.sidebar.slider(
    'Year Range',
    int(df['year'].min()),
    int(df['year'].max()),
    (2015, int(df['year'].max()))
)

# Era filter
if 'era' in df.columns:
    eras = st.sidebar.multiselect(
        'Eras',
        sorted(df['era'].dropna().unique()),
        default=None
    )
else:
    eras = None

# Price regime filter
if 'price_regime_mom' in df.columns:
    regimes = st.sidebar.multiselect(
        'Price Regimes',
        sorted(df['price_regime_mom'].dropna().unique()),
        default=None
    )
else:
    regimes = None

# Data completeness
completeness = st.sidebar.slider(
    'Min Data Completeness (%)',
    0, 100, 50
)

# Apply filters
filtered_df = get_filtered_data(df, commodities, categories, year_range, eras, regimes, completeness)

# ============================================================================
# PAGE ROUTING
# ============================================================================

page = st.sidebar.radio(
    'Pages',
    ['📊 Overview', '🔍 Commodity Explorer', '📈 Price Intelligence',
     '🤖 ML Prediction', '⚖️ Comparison', '📅 Era Analysis', '📋 Data Table'],
    label_visibility='collapsed'
)

# ============================================================================
# PAGE 1: OVERVIEW
# ============================================================================

if page == '📊 Overview':
    st.title('📊 Commodity Price Overview')

    if len(filtered_df) == 0:
        st.warning('No data available for selected filters.')
    else:
        # Latest data
        latest = filtered_df.sort_values('date').iloc[-1]

        # KPIs
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.markdown(create_kpi_card(
                f"${latest['price_nominal_usd']:.2f}",
                "Latest Price"
            ), unsafe_allow_html=True)

        with col2:
            mom = latest['price_mom_pct']
            st.markdown(create_kpi_card(
                f"{mom:+.2f}%",
                "MoM Change",
                delta_color='positive' if mom > 0 else 'negative'
            ), unsafe_allow_html=True)

        with col3:
            yoy = latest['price_yoy_pct']
            st.markdown(create_kpi_card(
                f"{yoy:+.2f}%",
                "YoY Change",
                delta_color='positive' if yoy > 0 else 'negative'
            ), unsafe_allow_html=True)

        with col4:
            vol = filtered_df['price_12m_volatility'].mean()
            st.markdown(create_kpi_card(
                f"{vol:.2f}%",
                "Avg Volatility"
            ), unsafe_allow_html=True)

        with col5:
            ath_count = filtered_df['is_all_time_high'].sum()
            st.markdown(create_kpi_card(
                f"{int(ath_count)}",
                "ATH Events"
            ), unsafe_allow_html=True)

        st.divider()

        # Charts
        tab1, tab2, tab3, tab4 = st.tabs(['Index', 'Category Analysis', 'Heatmap', 'Price Trend'])

        # Tab 1: Multi-commodity index
        with tab1:
            fig = go.Figure()
            for commodity in filtered_df['commodity_name'].unique():
                data = filtered_df[filtered_df['commodity_name'] == commodity].sort_values('date')
                fig.add_trace(go.Scatter(
                    x=data['date'], y=data['price_index_2000_base'],
                    name=commodity, mode='lines',
                    line=dict(width=2)
                ))
            fig.update_layout(
                title='Price Index (2000 = 100)',
                xaxis_title='Date',
                yaxis_title='Index',
                hovermode='x unified',
                template='plotly_white',
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

        # Tab 2: Category analysis
        with tab2:
            if 'category' in filtered_df.columns and filtered_df['category'].notna().sum() > 0:
                cat_data = filtered_df.groupby('category').agg({
                    'price_mom_pct': 'mean',
                    'price_nominal_usd': 'count'
                }).reset_index()
                cat_data.columns = ['Category', 'Avg MoM %', 'Count']

                fig = px.bar(cat_data, x='Category', y='Avg MoM %',
                            color='Avg MoM %', color_continuous_scale='RdYlGn_r')
                fig.update_layout(height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

        # Tab 3: Heatmap
        with tab3:
            if 'month' in filtered_df.columns:
                heatmap_data = filtered_df.groupby(['year', 'month'])['price_mom_pct'].mean().reset_index()
                pivot = heatmap_data.pivot(index='month', columns='year', values='price_mom_pct')

                fig = go.Figure(data=go.Heatmap(
                    z=pivot.values, x=pivot.columns, y=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][:len(pivot)],
                    colorscale='RdYlGn_r'
                ))
                fig.update_layout(title='MoM % Heatmap', height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

        # Tab 4: Price trend with ATH/ATL
        with tab4:
            fig = go.Figure()
            for commodity in filtered_df['commodity_name'].unique():
                data = filtered_df[filtered_df['commodity_name'] == commodity].sort_values('date')
                fig.add_trace(go.Scatter(
                    x=data['date'], y=data['price_nominal_usd'],
                    name=commodity, mode='lines',
                    line=dict(width=2)
                ))

            # Add ATH markers
            ath_data = filtered_df[filtered_df['is_all_time_high'] == True]
            if len(ath_data) > 0:
                fig.add_trace(go.Scatter(
                    x=ath_data['date'], y=ath_data['price_nominal_usd'],
                    mode='markers', name='All Time High',
                    marker=dict(size=8, color='gold', symbol='star')
                ))

            fig.update_layout(
                title='Price Trend with ATH Markers',
                xaxis_title='Date',
                yaxis_title='Price (USD)',
                hovermode='x unified',
                template='plotly_white',
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 2: COMMODITY EXPLORER
# ============================================================================

elif page == '🔍 Commodity Explorer':
    st.title('🔍 Commodity Explorer')

    commodity = st.selectbox('Select Commodity', sorted(filtered_df['commodity_name'].unique()))

    if commodity:
        commodity_df = filtered_df[filtered_df['commodity_name'] == commodity].sort_values('date')

        if len(commodity_df) == 0:
            st.warning(f'No data for {commodity}')
        else:
            # KPIs
            current = commodity_df.iloc[-1]['price_nominal_usd']
            peak = commodity_df['price_nominal_usd'].max()
            trough = commodity_df['price_nominal_usd'].min()
            avg_5y = commodity_df['price_12m_avg'].mean() if len(commodity_df) > 12 else current

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric('Current Price', f'${current:.2f}')
            with col2:
                st.metric('Peak', f'${peak:.2f}')
            with col3:
                st.metric('Trough', f'${trough:.2f}')
            with col4:
                st.metric('Avg (12M)', f'${avg_5y:.2f}')

            st.divider()

            # Charts
            tab1, tab2, tab3, tab4, tab5 = st.tabs(['Price & MA', 'Volatility', 'Distribution', 'MoM vs YoY', 'Seasonality'])

            # Tab 1: Price + moving averages
            with tab1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=commodity_df['date'], y=commodity_df['price_nominal_usd'],
                                        name='Price', line=dict(color=COLORS['primary'])))
                fig.add_trace(go.Scatter(x=commodity_df['date'], y=commodity_df['price_3m_avg'],
                                        name='3M MA', line=dict(dash='dash', color=COLORS['accent'])))
                fig.add_trace(go.Scatter(x=commodity_df['date'], y=commodity_df['price_12m_avg'],
                                        name='12M MA', line=dict(dash='dash', color=COLORS['green'])))
                fig.update_layout(title='Price & Moving Averages', height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

            # Tab 2: Volatility
            with tab2:
                fig = px.line(commodity_df, x='date', y='price_12m_volatility',
                             title='12M Rolling Volatility', markers=True)
                fig.update_layout(height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

            # Tab 3: Distribution
            with tab3:
                fig = make_subplots(specs=[[{'secondary_y': True}]])
                fig.add_trace(go.Histogram(x=commodity_df['price_nominal_usd'], name='Histogram', nbinsx=30),
                             secondary_y=False)
                fig.add_trace(go.Box(x=commodity_df['price_nominal_usd'], name='Box', boxmean='sd'),
                             secondary_y=False)
                fig.update_layout(title='Price Distribution', height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

            # Tab 4: MoM vs YoY scatter
            with tab4:
                scatter_df = commodity_df.dropna(subset=['price_mom_pct', 'price_yoy_pct'])
                fig = px.scatter(scatter_df, x='price_mom_pct', y='price_yoy_pct',
                               color='price_regime_mom' if 'price_regime_mom' in scatter_df.columns else None,
                               title='MoM vs YoY', hover_data=['date'])
                fig.update_layout(height=500, template='plotly_white')
                st.plotly_chart(fig, use_container_width=True)

            # Tab 5: Seasonality
            with tab5:
                if 'month' in commodity_df.columns:
                    seasonality = commodity_df.groupby('month')['price_mom_pct'].mean()
                    fig = px.bar(x=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][:len(seasonality)],
                                y=seasonality.values, title='Average MoM by Month')
                    fig.update_layout(height=500, template='plotly_white')
                    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 3: PRICE INTELLIGENCE
# ============================================================================

elif page == '📈 Price Intelligence':
    st.title('📈 Price Intelligence & Trading Signals')

    if len(filtered_df) == 0:
        st.warning('No data available.')
    else:
        # Regime distribution
        col1, col2 = st.columns(2)

        with col1:
            if 'price_regime_mom' in filtered_df.columns:
                regime_counts = filtered_df['price_regime_mom'].value_counts()
                fig = px.pie(values=regime_counts.values, names=regime_counts.index,
                            title='Price Regime Distribution')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Gauge charts
            latest = filtered_df.sort_values('date').iloc[-1]

            gauge_col1, gauge_col2 = st.columns(2)
            with gauge_col1:
                fig = go.Figure(go.Indicator(
                    mode='gauge+number',
                    value=latest['price_mom_pct'],
                    title='MoM %',
                    gauge={'axis': {'range': [-10, 10]},
                           'bar': {'color': COLORS['primary']}}
                ))
                st.plotly_chart(fig, use_container_width=True)

            with gauge_col2:
                fig = go.Figure(go.Indicator(
                    mode='gauge+number',
                    value=latest['price_yoy_pct'],
                    title='YoY %',
                    gauge={'axis': {'range': [-30, 30]},
                           'bar': {'color': COLORS['accent']}}
                ))
                st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Trading signals
        st.subheader('Trading Signals (Last 36 Months)')

        signal_df = filtered_df.copy()
        signal_df['Signal'] = signal_df.apply(get_trading_signal, axis=1)
        signal_df = signal_df.sort_values('date', ascending=False).head(36)

        # Create styled signal table
        display_cols = ['date', 'commodity_name', 'price_nominal_usd', 'price_mom_pct', 'price_12m_avg', 'Signal']
        signal_display = signal_df[display_cols].copy()
        signal_display.columns = ['Date', 'Commodity', 'Price', 'MoM %', '12M Avg', 'Signal']

        st.dataframe(
            signal_display.style.map(lambda x: 'background-color: #00A651; color: white;' if x == 'BUY' else
                                    'background-color: #F05A28; color: white;' if x == 'SELL' else
                                    'background-color: #999; color: white;' if x == 'HOLD' else '',
                                    subset=['Signal']).format({
                'Price': '${:.2f}',
                'MoM %': '{:.2f}%',
                '12M Avg': '${:.2f}'
            }),
            use_container_width=True
        )

        # Signal distribution over time
        st.subheader('Signal Distribution by Year')
        signal_yearly = filtered_df.copy()
        signal_yearly['Signal'] = signal_yearly.apply(get_trading_signal, axis=1)
        signal_yearly = signal_yearly.groupby(['year', 'Signal']).size().reset_index(name='count')

        fig = px.bar(signal_yearly, x='year', y='count', color='Signal',
                    barmode='stack', color_discrete_map={'BUY': '#00A651', 'SELL': '#F05A28', 'HOLD': '#999'})
        fig.update_layout(height=400, template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 4: ML PREDICTION
# ============================================================================

elif page == '🤖 ML Prediction':
    st.title('🤖 ML Prediction & Forecasting')

    commodity = st.selectbox('Select Commodity for Prediction', sorted(filtered_df['commodity_name'].unique()), key='ml_commodity')

    col1, col2 = st.columns(2)
    with col1:
        cutoff_year = st.slider('Training Data Cutoff Year', 2000, int(df['year'].max())-1, 2023)
    with col2:
        forecast_horizon = st.slider('Forecast Horizon (months)', 3, 24, 12)

    if commodity:
        commodity_df = df[df['commodity_name'] == commodity].sort_values('date')

        if len(commodity_df) < 50:
            st.warning(f'Insufficient data for {commodity} (need ≥50 observations)')
        else:
            with st.spinner('Training XGBoost model...'):
                result = prepare_ml_features(commodity_df, test_size=0.2)

                if result[0] is None:
                    st.error('Cannot prepare features for this commodity.')
                else:
                    (X_train, X_test, y_train, y_test), (X_orig, X_test_orig), scaler, processed_df = result

                    model, predictions = train_model(X_train, X_test, y_train, y_test)

                    # Model Performance
                    st.subheader('Model Performance')

                    metrics = calculate_metrics(y_test, predictions)
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric('MAE', f"${metrics['MAE']:.2f}")
                    with col2:
                        st.metric('RMSE', f"${metrics['RMSE']:.2f}")
                    with col3:
                        st.metric('R² Score', f"{metrics['R²']:.4f}")
                    with col4:
                        st.metric('MAPE', f"{metrics['MAPE']:.2f}%")

                    st.divider()

                    # Actual vs Predicted
                    col1, col2 = st.columns(2)

                    with col1:
                        fig = go.Figure()
                        test_dates = processed_df.iloc[-len(y_test):]['date'].values

                        fig.add_trace(go.Scatter(x=test_dates, y=y_test, name='Actual',
                                               line=dict(color=COLORS['primary'], width=2)))
                        fig.add_trace(go.Scatter(x=test_dates, y=predictions, name='Predicted',
                                               line=dict(color=COLORS['orange'], width=2)))
                        fig.update_layout(title='Actual vs Predicted (Test Set)', height=400, template='plotly_white',
                                        hovermode='x unified')
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        # Feature importance
                        feature_names = ['price_lag_1', 'price_lag_3', 'price_lag_6', 'price_lag_12',
                                      'rolling_std', 'rolling_mean', 'regime', 'quarter']
                        importances = model.feature_importances_[:8]

                        importance_df = pd.DataFrame({
                            'Feature': feature_names[:len(importances)],
                            'Importance': importances
                        }).sort_values('Importance', ascending=True)

                        fig = px.barh(importance_df, x='Importance', y='Feature',
                                     title='Feature Importance', color='Importance',
                                     color_continuous_scale='Viridis')
                        fig.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)

                    st.divider()

                    # Future forecast
                    st.subheader('Price Forecast')

                    last_price = commodity_df['price_nominal_usd'].iloc[-1]
                    forecast_dates = pd.date_range(
                        start=commodity_df['date'].max() + pd.Timedelta(days=30),
                        periods=forecast_horizon,
                        freq='MS'
                    )

                    # Simple trend-based forecast
                    recent_trend = commodity_df['price_mom_pct'].tail(12).mean() / 100
                    forecast_prices = [last_price * ((1 + recent_trend) ** i) for i in range(1, forecast_horizon + 1)]

                    # Confidence bands
                    std_error = np.std(y_test - predictions)
                    upper_band = [p + 1.96 * std_error for p in forecast_prices]
                    lower_band = [p - 1.96 * std_error for p in forecast_prices]

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=commodity_df['date'].tail(60), y=commodity_df['price_nominal_usd'].tail(60),
                                            name='Recent Price', line=dict(color=COLORS['primary'], width=2)))
                    fig.add_trace(go.Scatter(x=forecast_dates, y=forecast_prices,
                                            name='Forecast', line=dict(color=COLORS['orange'], width=2)))
                    fig.add_trace(go.Scatter(x=forecast_dates, y=upper_band,
                                            fill=None, line=dict(width=0), showlegend=False))
                    fig.add_trace(go.Scatter(x=forecast_dates, y=lower_band,
                                            fill='tonexty', name='95% CI', line=dict(width=0),
                                            fillcolor='rgba(0, 157, 250, 0.2)'))
                    fig.update_layout(title='Price Forecast with 95% Confidence Bands', height=500,
                                    template='plotly_white', hovermode='x unified')
                    st.plotly_chart(fig, use_container_width=True)

                    # Download forecast
                    forecast_output = pd.DataFrame({
                        'Date': forecast_dates,
                        'Forecast': forecast_prices,
                        'Upper_95': upper_band,
                        'Lower_95': lower_band
                    })

                    csv = forecast_output.to_csv(index=False)
                    st.download_button('📥 Download Forecast CSV', csv, 'forecast.csv', 'text/csv')

                    st.divider()

                    # Future Year Prediction
                    st.subheader('🔮 Predict Specific Year')

                    future_year = st.slider('Select Year to Predict', 2025, 2035, 2027)

                    if st.button('Generate Year Prediction', key='year_pred_btn'):
                        # Calculate months ahead
                        current_date = commodity_df['date'].max()
                        target_date = pd.Timestamp(year=future_year, month=1, day=1)
                        months_ahead = (target_date.year - current_date.year) * 12 + (target_date.month - current_date.month)

                        if months_ahead < 3:
                            st.warning(f'Selected year must be at least 3 months in the future.')
                        elif months_ahead > 120:
                            st.warning(f'Prediction too far in future (max 10 years).')
                        else:
                            with st.spinner(f'Predicting prices for {future_year}...'):
                                # Generate monthly predictions for the target year
                                year_forecast_dates = pd.date_range(
                                    start=pd.Timestamp(year=future_year, month=1, day=1),
                                    end=pd.Timestamp(year=future_year, month=12, day=31),
                                    freq='MS'
                                )

                                # Use trend-based extrapolation
                                base_price = commodity_df['price_nominal_usd'].iloc[-1]
                                monthly_trend = commodity_df['price_mom_pct'].tail(24).mean() / 100

                                year_prices = []
                                for i, date in enumerate(year_forecast_dates):
                                    months_from_now = (date.year - current_date.year) * 12 + (date.month - current_date.month)
                                    price = base_price * ((1 + monthly_trend) ** months_from_now)
                                    year_prices.append(price)

                                # Create results dataframe
                                year_pred_df = pd.DataFrame({
                                    'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
                                    'Predicted Price': year_prices,
                                    'MoM Change %': [((year_prices[i] - year_prices[i-1]) / year_prices[i-1] * 100) if i > 0 else monthly_trend * 100 for i in range(len(year_prices))]
                                })

                                col1, col2 = st.columns(2)

                                with col1:
                                    # Year forecast chart
                                    fig = go.Figure()
                                    fig.add_trace(go.Scatter(
                                        x=year_pred_df['Month'],
                                        y=year_pred_df['Predicted Price'],
                                        mode='lines+markers',
                                        fill='tozeroy',
                                        name=f'{future_year} Forecast',
                                        line=dict(color=COLORS['orange'], width=3),
                                        marker=dict(size=8)
                                    ))
                                    fig.update_layout(
                                        title=f'{commodity} - {future_year} Monthly Forecast',
                                        xaxis_title='Month',
                                        yaxis_title='Price (USD)',
                                        height=500,
                                        template='plotly_white',
                                        hovermode='x unified'
                                    )
                                    st.plotly_chart(fig, use_container_width=True)

                                with col2:
                                    # Statistics
                                    st.metric('Avg Price', f"${np.mean(year_prices):.2f}")
                                    st.metric('Min Price', f"${np.min(year_prices):.2f}")
                                    st.metric('Max Price', f"${np.max(year_prices):.2f}")
                                    st.metric('Price Range', f"${np.max(year_prices) - np.min(year_prices):.2f}")

                                st.divider()

                                # Monthly breakdown table
                                st.subheader(f'📊 Monthly Breakdown - {future_year}')
                                st.dataframe(
                                    year_pred_df.style.format({
                                        'Predicted Price': '${:.2f}',
                                        'MoM Change %': '{:.2f}%'
                                    }).highlight_max(subset=['Predicted Price'], color='#FDB714').highlight_min(subset=['Predicted Price'], color='#009FDA'),
                                    use_container_width=True
                                )

                                # Download year forecast
                                year_csv = year_pred_df.to_csv(index=False)
                                st.download_button(
                                    f'📥 Download {future_year} Forecast',
                                    year_csv,
                                    f'{commodity}_{future_year}_forecast.csv',
                                    'text/csv'
                                )


# ============================================================================
# PAGE 5: COMPARISON
# ============================================================================

elif page == '⚖️ Comparison':
    st.title('⚖️ Commodity Comparison')

    if len(filtered_df) < 2:
        st.warning('Select at least 2 commodities to compare.')
    else:
        tab1, tab2, tab3, tab4, tab5 = st.tabs(['Correlation', 'Performance', 'Index', 'Volatility', 'Rolling Corr'])

        # Tab 1: Correlation heatmap
        with tab1:
            pivot_prices = filtered_df.pivot_table(
                values='price_nominal_usd',
                index='date',
                columns='commodity_name'
            )
            corr = pivot_prices.corr()

            fig = px.imshow(corr, text_auto=True, aspect='auto',
                          color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
            fig.update_layout(title='Commodity Price Correlation Matrix', height=500)
            st.plotly_chart(fig, use_container_width=True)

        # Tab 2: Performance ranking
        with tab2:
            perf_data = []
            for commodity in filtered_df['commodity_name'].unique():
                data = filtered_df[filtered_df['commodity_name'] == commodity].sort_values('date')
                if len(data) > 1:
                    start_price = data['price_nominal_usd'].iloc[0]
                    end_price = data['price_nominal_usd'].iloc[-1]
                    return_pct = ((end_price - start_price) / start_price) * 100
                    perf_data.append({'Commodity': commodity, 'Return %': return_pct})

            perf_df = pd.DataFrame(perf_data).sort_values('Return %', ascending=False)
            fig = px.bar(perf_df, x='Commodity', y='Return %', color='Return %',
                        color_continuous_scale='RdYlGn_r')
            fig.update_layout(height=400, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        # Tab 3: Normalized index
        with tab3:
            fig = go.Figure()
            for commodity in filtered_df['commodity_name'].unique():
                data = filtered_df[filtered_df['commodity_name'] == commodity].sort_values('date')
                normalized = (data['price_nominal_usd'] / data['price_nominal_usd'].iloc[0]) * 100
                fig.add_trace(go.Scatter(x=data['date'], y=normalized, name=commodity, mode='lines'))
            fig.update_layout(title='Normalized Price Index (Base=100)', yaxis_title='Index', height=500, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        # Tab 4: Volatility boxplot
        with tab4:
            fig = px.box(filtered_df, x='commodity_name', y='price_12m_volatility',
                        title='12M Volatility by Commodity')
            fig.update_layout(height=400, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        # Tab 5: Rolling correlation (2 commodities)
        with tab5:
            commodities_list = sorted(filtered_df['commodity_name'].unique())
            if len(commodities_list) >= 2:
                comm1 = st.selectbox('Commodity 1', commodities_list)
                comm2 = st.selectbox('Commodity 2', commodities_list, index=1 if len(commodities_list) > 1 else 0)

                data1 = filtered_df[filtered_df['commodity_name'] == comm1][['date', 'price_nominal_usd']].sort_values('date')
                data2 = filtered_df[filtered_df['commodity_name'] == comm2][['date', 'price_nominal_usd']].sort_values('date')

                merged = data1.merge(data2, on='date', suffixes=('_1', '_2')).dropna()

                if len(merged) > 12:
                    rolling_corr = merged[['price_nominal_usd_1', 'price_nominal_usd_2']].rolling(12).corr().unstack()

                    fig = px.line(x=merged['date'], y=rolling_corr[('price_nominal_usd_1', 'price_nominal_usd_2')],
                                 title=f'12M Rolling Correlation: {comm1} vs {comm2}', markers=True)
                    fig.update_layout(height=400, template='plotly_white', yaxis_title='Correlation')
                    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE 6: ERA ANALYSIS
# ============================================================================

elif page == '📅 Era Analysis':
    st.title('📅 Era Analysis')

    if 'era' not in filtered_df.columns or filtered_df['era'].isna().all():
        st.warning('Era data not available in dataset.')
    else:
        st.subheader('Era Timeline & Price Analysis')

        # Era statistics
        era_stats = filtered_df.groupby('era').agg({
            'price_nominal_usd': ['mean', 'min', 'max'],
            'price_12m_volatility': 'mean',
            'date': ['min', 'max']
        }).round(2)

        st.dataframe(era_stats, use_container_width=True)

        st.divider()

        col1, col2 = st.columns(2)

        # Tab 1: Avg price by era
        with col1:
            era_price = filtered_df.groupby('era')['price_nominal_usd'].mean().reset_index()
            fig = px.bar(era_price, x='era', y='price_nominal_usd',
                        title='Average Price by Era', color='price_nominal_usd',
                        color_continuous_scale='Viridis')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Tab 2: Volatility by era
        with col2:
            era_vol = filtered_df.groupby('era')['price_12m_volatility'].mean().reset_index()
            fig = px.bar(era_vol, x='era', y='price_12m_volatility',
                        title='Average Volatility by Era', color='price_12m_volatility',
                        color_continuous_scale='Reds')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Regime distribution by era
        if 'price_regime_mom' in filtered_df.columns:
            regime_era = filtered_df.groupby(['era', 'price_regime_mom']).size().reset_index(name='count')
            fig = px.bar(regime_era, x='era', y='count', color='price_regime_mom',
                        barmode='stack', title='Price Regime Distribution by Era')
            fig.update_layout(height=400, template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Price shocks
        st.subheader('Price Shocks (|MoM| > 10%)')
        shocks = filtered_df[filtered_df['price_mom_pct'].abs() > 10][
            ['date', 'commodity_name', 'price_nominal_usd', 'price_mom_pct', 'era']
        ].sort_values('date', ascending=False)

        if len(shocks) > 0:
            st.dataframe(shocks.head(50), use_container_width=True)
        else:
            st.info('No price shocks detected.')

# ============================================================================
# PAGE 7: DATA TABLE
# ============================================================================

elif page == '📋 Data Table':
    st.title('📋 Data Exploration & Export')

    # Additional filters
    col1, col2, col3 = st.columns(3)

    with col1:
        mom_range = st.slider('MoM % Range', -20.0, 20.0, (-20.0, 20.0))

    with col2:
        regime_filter = []
        if 'price_regime_mom' in filtered_df.columns:
            regime_filter = st.multiselect('Regime', filtered_df['price_regime_mom'].unique(), default=None)

    with col3:
        completeness_filter = st.slider('Min Completeness %', 0, 100, 0)

    # Apply additional filters
    display_df = filtered_df.copy()
    display_df = display_df[
        (display_df['price_mom_pct'] >= mom_range[0]) &
        (display_df['price_mom_pct'] <= mom_range[1])
    ]
    if completeness_filter > 0:
        display_df = display_df[display_df['row_completeness_pct'] >= completeness_filter]
    if regime_filter:
        display_df = display_df[display_df['price_regime_mom'].isin(regime_filter)]

    st.subheader(f'Data Records: {len(display_df)}')

    # Display table with styling
    display_cols = ['date', 'commodity_name', 'price_nominal_usd', 'price_mom_pct',
                   'price_yoy_pct', 'price_12m_volatility', 'is_all_time_high']

    table_df = display_df[display_cols].copy()
    table_df.columns = ['Date', 'Commodity', 'Price', 'MoM %', 'YoY %', 'Volatility', 'ATH']

    # Styled dataframe
    def color_mom(val):
        if pd.isna(val):
            return ''
        return 'background-color: #00A651; color: white;' if val > 0 else 'background-color: #F05A28; color: white;'

    def color_ath(val):
        return 'background-color: #FDB714; color: black;' if val else ''

    styled = table_df.style.format({
        'Price': '${:.2f}',
        'MoM %': '{:.2f}%',
        'YoY %': '{:.2f}%',
        'Volatility': '{:.2f}%'
    }).applymap(color_mom, subset=['MoM %']).applymap(color_ath, subset=['ATH'])

    st.dataframe(styled, use_container_width=True, height=600)

    st.divider()

    # Export options
    st.subheader('Export Data')

    col1, col2, col3 = st.columns(3)

    with col1:
        csv = display_df.to_csv(index=False)
        st.download_button('📥 CSV', csv, 'commodity_data.csv', 'text/csv')

    with col2:
        json_str = display_df.to_json(orient='records', indent=2)
        st.download_button('📥 JSON', json_str, 'commodity_data.json', 'application/json')

    with col3:
        summary = {
            'Total Records': len(display_df),
            'Commodities': display_df['commodity_name'].nunique(),
            'Date Range': f"{display_df['date'].min()} to {display_df['date'].max()}",
            'Avg Price': float(display_df['price_nominal_usd'].mean()),
            'Avg Volatility': float(display_df['price_12m_volatility'].mean())
        }
        summary_json = pd.Series(summary).to_json()
        st.download_button('📥 Summary', summary_json, 'summary.json', 'application/json')

st.sidebar.divider()
st.sidebar.info('📊 Commodity Price Intelligence Dashboard v1.0')
