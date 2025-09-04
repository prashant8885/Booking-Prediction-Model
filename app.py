import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Booking Prediction Model",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Booking Prediction Model")

# Enhanced model loading with multiple fallbacks
@st.cache_resource
def load_model_with_fallbacks():
    fallback_created = False
    
    try:
        # Try multiple loading methods
        methods = [
            ('pickle', lambda f: pickle.load(f)),
            ('joblib', lambda f: joblib.load(f)),
            ('latin1 encoding', lambda f: pickle.load(f, encoding='latin1')),
            ('bytes encoding', lambda f: pickle.load(f, encoding='bytes')),
        ]
        
        for method_name, loader in methods:
            try:
                with open('best_booking_model.pkl', 'rb') as file:
                    model = loader(file)
                    st.success(f"Model loaded successfully using {method_name}")
                    return model, False
            except Exception as e:
                st.warning(f"Failed to load with {method_name}: {str(e)[:100]}...")
                continue
        
        # If all methods fail, create a simple fallback model
        st.error("""
        ⚠️ Could not load the trained model. This is usually due to:
        - Python version mismatch
        - Library version differences
        - Corrupted model file
        
        Using fallback prediction logic based on business rules.
        """)
        
        fallback_created = True
        return create_fallback_model(), True
        
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        fallback_created = True
        return create_fallback_model(), True

def create_fallback_model():
    """Create a simple rule-based fallback model"""
    class FallbackModel:
        def predict(self, X):
            # Simple rule-based predictions
            if hasattr(X, 'shape') and len(X.shape) > 1:
                # For batch prediction
                return np.array([self._predict_single(row) for row in X])
            else:
                # For single prediction
                return np.array([self._predict_single(X)])
        
        def predict_proba(self, X):
            # Return dummy probabilities
            if hasattr(X, 'shape') and len(X.shape) > 1:
                batch_size = X.shape[0]
                return np.array([[0.6, 0.1, 0.1, 0.1, 0.1]] * batch_size)
            else:
                return np.array([[0.6, 0.1, 0.1, 0.1, 0.1]])
        
        def _predict_single(self, features):
            # Simple rules based on common patterns
            try:
                # Assuming features are in order: [Booking Value, Distance, Ratings, etc.]
                booking_value = features[11] if len(features) > 11 else 0
                distance = features[12] if len(features) > 12 else 0
                driver_rating = features[13] if len(features) > 13 else 0
                
                if driver_rating < 3.0:
                    return 1  # Driver cancellation likely
                elif booking_value < 10.0:
                    return 4  # Payment issue likely
                elif distance > 50.0:
                    return 2  # Customer cancellation likely
                else:
                    return 0  # Success likely
            except:
                return 0  # Default to success
    
    return FallbackModel()

# Load model
model, is_fallback = load_model_with_fallbacks()

# Feature names (based on your model structure)
feature_names = [
    'Date', 'Time', 'Booking ID', 'Customer ID', 'Vehicle Type',
    'Pickup Location', 'Drop Location', 'Avg VTAT', 'Avg CTAT',
    'Cancelled Rides by Driver', 'Driver Cancellation Reason',
    'Booking Value', 'Ride Distance', 'Driver Ratings',
    'Customer Rating', 'Payment Method'
]

# Class labels
class_labels = {
    0: 'Completed Successfully ✅',
    1: 'Driver Cancelled 🚫', 
    2: 'Customer Cancelled 🙅',
    3: 'Technical Issue 🔧',
    4: 'Payment Failed 💳'
}

# Categorical mappings (same as single prediction)
vehicle_types = ['Sedan', 'SUV', 'Hatchback', 'Luxury', 'Van']
locations = ['Downtown', 'Airport', 'Suburb', 'Mall', 'Station', 'Hotel']
cancellation_reasons = ['None', 'Traffic', 'Emergency', 'Vehicle Issue', 'Customer Cancelled']
payment_methods = ['Credit Card', 'Debit Card', 'Cash', 'Wallet', 'UPI']

categorical_mapping = {
    'Vehicle Type': {v: i for i, v in enumerate(vehicle_types)},
    'Pickup Location': {v: i for i, v in enumerate(locations)},
    'Drop Location': {v: i for i, v in enumerate(locations)},
    'Driver Cancellation Reason': {v: i for i, v in enumerate(cancellation_reasons)},
    'Payment Method': {v: i for i, v in enumerate(payment_methods)}
}

# Create tabs
tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])

if is_fallback:
    st.warning("⚠️ Using fallback prediction mode. For accurate predictions, please ensure:")
    st.write("- Python 3.8+ is used")
    st.write("- scikit-learn version matches the training environment")
    st.write("- The model file is not corrupted")

with tab1:
    st.header("Single Booking Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        input_data = {}
        booking_date = st.date_input("Booking Date", datetime.now())
        booking_time = st.time_input("Booking Time", datetime.now().time())
        
        input_data['Date'] = booking_date.toordinal()
        input_data['Time'] = booking_time.hour * 3600 + booking_time.minute * 60 + booking_time.second
        
        input_data['Booking ID'] = st.number_input("Booking ID", min_value=1, value=1000)
        input_data['Customer ID'] = st.number_input("Customer ID", min_value=1, value=500)
        input_data['Avg VTAT'] = st.number_input("Avg Vehicle Turnaround Time", min_value=0.0, value=15.0)
        input_data['Avg CTAT'] = st.number_input("Avg Customer Turnaround Time", min_value=0.0, value=10.0)
        input_data['Cancelled Rides by Driver'] = st.number_input("Cancelled Rides by Driver", min_value=0, value=0)
        input_data['Booking Value'] = st.number_input("Booking Value ($)", min_value=0.0, value=25.0)
        input_data['Ride Distance'] = st.number_input("Ride Distance (km)", min_value=0.0, value=5.0)
        input_data['Driver Ratings'] = st.slider("Driver Ratings", 1.0, 5.0, 4.5)
        input_data['Customer Rating'] = st.slider("Customer Rating", 1.0, 5.0, 4.8)
    
    with col2:
        input_data['Vehicle Type'] = st.selectbox("Vehicle Type", vehicle_types)
        input_data['Pickup Location'] = st.selectbox("Pickup Location", locations)
        input_data['Drop Location'] = st.selectbox("Drop Location", locations)
        input_data['Driver Cancellation Reason'] = st.selectbox("Driver Cancellation Reason", cancellation_reasons)
        input_data['Payment Method'] = st.selectbox("Payment Method", payment_methods)
        
        # Apply categorical encoding
        for feature, mapping in categorical_mapping.items():
            input_data[feature] = mapping[input_data[feature]]

    if st.button("Predict", type="primary"):
        try:
            input_array = np.array([[input_data[feature] for feature in feature_names]])
            prediction = model.predict(input_array)
            prediction_proba = model.predict_proba(input_array)
            
            predicted_class = class_labels.get(prediction[0], f'Class {prediction[0]}')
            
            st.success(f"Prediction: **{predicted_class}**")
            
            st.subheader("Confidence Scores:")
            for i, prob in enumerate(prediction_proba[0]):
                class_name = class_labels.get(i, f'Class {i}')
                st.write(f"{class_name}: {prob:.2%}")
                
        except Exception as e:
            st.error(f"Prediction error: {e}")

with tab2:
    st.header("Batch Prediction from CSV")
    
    # File upload section
    uploaded_file = st.file_uploader(
        "Upload CSV file with booking data", 
        type=['csv'],
        help="CSV should contain columns matching the feature names"
    )
    
    if uploaded_file is not None:
        try:
            # Read the CSV file
            df = pd.read_csv(uploaded_file)
            
            st.success("✅ File uploaded successfully!")
            
            # Show preview
            st.subheader("Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            st.write(f"📊 Total records: {len(df)}")
            
            # Check for required columns
            missing_cols = set(feature_names) - set(df.columns)
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                st.info("💡 Please ensure your CSV contains all the following columns:")
                st.write(feature_names)
            else:
                st.success("✅ All required columns are present!")
                
                # Show data types
                st.subheader("Data Types")
                st.write(df.dtypes.astype(str))
                
                # Preprocessing options
                st.subheader("Data Preprocessing")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Handle missing values
                    missing_strategy = st.selectbox(
                        "Handle missing values",
                        ["Skip rows", "Fill with mean", "Fill with median", "Fill with zero"]
                    )
                    
                    # Date conversion
                    convert_dates = st.checkbox("Convert date columns", value=True)
                
                with col2:
                    # Categorical encoding
                    encode_categorical = st.checkbox("Encode categorical variables", value=True)
                    
                    # Normalization
                    normalize_numeric = st.checkbox("Normalize numeric features", value=False)
                
                if st.button("Process and Predict", type="primary", key="batch_predict"):
                    with st.spinner("🔄 Processing data and making predictions..."):
                        try:
                            # Create a copy for processing
                            df_processed = df.copy()
                            
                            # Handle missing values
                            if missing_strategy == "Skip rows":
                                initial_count = len(df_processed)
                                df_processed = df_processed.dropna(subset=feature_names)
                                removed_count = initial_count - len(df_processed)
                                if removed_count > 0:
                                    st.warning(f"Removed {removed_count} rows with missing values")
                            elif missing_strategy == "Fill with mean":
                                numeric_cols = df_processed[feature_names].select_dtypes(include=[np.number]).columns
                                df_processed[numeric_cols] = df_processed[numeric_cols].fillna(df_processed[numeric_cols].mean())
                            elif missing_strategy == "Fill with median":
                                numeric_cols = df_processed[feature_names].select_dtypes(include=[np.number]).columns
                                df_processed[numeric_cols] = df_processed[numeric_cols].fillna(df_processed[numeric_cols].median())
                            elif missing_strategy == "Fill with zero":
                                df_processed[feature_names] = df_processed[feature_names].fillna(0)
                            
                            # Convert date columns if needed
                            if convert_dates:
                                date_cols = ['Date', 'Time'] if 'Date' in df_processed.columns and 'Time' in df_processed.columns else []
                                for col in date_cols:
                                    if col in df_processed.columns:
                                        if col == 'Date':
                                            df_processed[col] = pd.to_datetime(df_processed[col]).apply(lambda x: x.toordinal())
                                        elif col == 'Time':
                                            df_processed[col] = pd.to_datetime(df_processed[col]).apply(
                                                lambda x: x.hour * 3600 + x.minute * 60 + x.second
                                            )
                            
                            # Encode categorical variables
                            if encode_categorical:
                                for col, mapping in categorical_mapping.items():
                                    if col in df_processed.columns:
                                        df_processed[col] = df_processed[col].map(mapping)
                                        # Fill any remaining NaN with 0 (unknown category)
                                        df_processed[col] = df_processed[col].fillna(0)
                            
                            # Ensure all features are numeric
                            for col in feature_names:
                                if col in df_processed.columns and df_processed[col].dtype == 'object':
                                    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)
                            
                            # Make predictions
                            X = df_processed[feature_names].values
                            predictions = model.predict(X)
                            probabilities = model.predict_proba(X)
                            
                            # Create results dataframe
                            results_df = df.copy()
                            results_df['Prediction'] = [class_labels.get(p, f'Class_{p}') for p in predictions]
                            
                            # Add confidence scores for each class
                            for i in range(probabilities.shape[1]):
                                class_name = class_labels.get(i, f'Class_{i}')
                                results_df[f'Confidence_{class_name}'] = probabilities[:, i]
                            
                            # Add prediction confidence (max probability)
                            results_df['Prediction_Confidence'] = probabilities.max(axis=1)
                            
                            # Display results
                            st.success(f"✅ Predictions completed for {len(results_df)} records!")
                            
                            # Summary statistics
                            st.subheader("Prediction Summary")
                            prediction_counts = results_df['Prediction'].value_counts()
                            st.bar_chart(prediction_counts)
                            
                            # Show results table
                            st.subheader("Prediction Results")
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Download results
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Predictions as CSV",
                                data=csv,
                                file_name="booking_predictions.csv",
                                mime="text/csv",
                                key="download_results"
                            )
                            
                            # Show some insights
                            st.subheader("📈 Insights")
                            most_common = prediction_counts.idxmax()
                            avg_confidence = results_df['Prediction_Confidence'].mean()
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Predictions", len(results_df))
                            with col2:
                                st.metric("Most Common Outcome", most_common)
                            with col3:
                                st.metric("Avg Confidence", f"{avg_confidence:.1%}")
                                
                        except Exception as e:
                            st.error(f"❌ Error during prediction: {str(e)}")
                            st.info("💡 Check that all columns have appropriate data types and values.")
                
        except Exception as e:
            st.error(f"❌ Error reading CSV file: {str(e)}")
    
    else:
        # Show template and instructions when no file is uploaded
        st.info("📋 Please upload a CSV file with the following columns:")
        
        # Create sample template
        sample_data = {
            'Date': ['2024-01-15', '2024-01-16'],
            'Time': ['14:30:00', '09:15:00'],
            'Booking ID': [1001, 1002],
            'Customer ID': [501, 502],
            'Vehicle Type': ['Sedan', 'SUV'],
            'Pickup Location': ['Downtown', 'Airport'],
            'Drop Location': ['Airport', 'Suburb'],
            'Avg VTAT': [15.5, 12.3],
            'Avg CTAT': [8.2, 7.5],
            'Cancelled Rides by Driver': [0, 1],
            'Driver Cancellation Reason': ['None', 'Traffic'],
            'Booking Value': [25.0, 18.5],
            'Ride Distance': [12.5, 8.2],
            'Driver Ratings': [4.8, 4.2],
            'Customer Rating': [4.9, 4.5],
            'Payment Method': ['Credit Card', 'Wallet']
        }
        
        sample_df = pd.DataFrame(sample_data)
        st.dataframe(sample_df, use_container_width=True)
        
        # Download template
        csv_template = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV Template",
            data=csv_template,
            file_name="booking_template.csv",
            mime="text/csv",
            key="download_template"
        )

# Sidebar with information and troubleshooting
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This application predicts booking outcomes using machine learning.
    
    **Supported prediction types:**
    - Single booking prediction
    - Batch prediction from CSV files
    """)
    
    st.header("🔧 Troubleshooting")
    st.markdown("""
    **If model loading fails:**
    1. Check Python version compatibility
    2. Ensure scikit-learn >= 1.0.0
    3. Verify the model file is complete
    4. Try re-training the model if possible
    
    **CSV file requirements:**
    - Must include all required columns
    - Date format: YYYY-MM-DD
    - Time format: HH:MM:SS
    - Categorical values should match predefined options
    """)
    
    st.header("📊 Feature Information")
    st.markdown("""
    **Required columns:**
    - Date, Time, Booking ID, Customer ID
    - Vehicle Type, Pickup/Drop Location
    - Performance metrics (VTAT, CTAT)
    - Booking Value, Ride Distance
    - Ratings, Payment Method
    """)

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit • Machine Learning Prediction System*")