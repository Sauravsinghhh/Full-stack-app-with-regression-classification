import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io
import base64

def get_basic_stats(df):
    """Returns basic shape and missing values info."""
    stats = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.apply(lambda x: str(x)).to_dict()
    }
    return stats

def get_summary_statistics(df):
    """Returns descriptive statistics for numerical columns."""
    return df.describe().to_dict()

def generate_correlation_matrix(df):
    """Generates a correlation heatmap and returns it as a base64 string."""
    # Filter for numerical columns only
    numerical_df = df.select_dtypes(include=['number'])
    
    if numerical_df.empty:
        return None
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return img_str

def perform_eda(file_path):
    """Master function to perform EDA on a given CSV file."""
    try:
        df = pd.read_csv(file_path)
        
        report = {
            "basic_stats": get_basic_stats(df),
            "summary_stats": get_summary_statistics(df),
            "correlation_matrix": generate_correlation_matrix(df)
        }
        return report
    except Exception as e:
        return {"error": str(e)}
