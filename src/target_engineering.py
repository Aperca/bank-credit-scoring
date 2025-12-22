"""
Creates high-risk labels using RFM analysis and K-means clustering
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class TargetVariableCreator:
    """
    Creates proxy target variable for credit risk using RFM clustering
    """
    
    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.high_risk_cluster = None
        
    def create_proxy_target(self, features_df):
        """
        Main method: Create high-risk proxy using RFM clustering
        Returns: DataFrame with 'is_high_risk' column
        """
        print("=" * 60)
        print("CREATING PROXY TARGET VARIABLE - TASK 4")
        print("=" * 60)
        
        # 1. Extract RFM features from processed data
        print("\n📊 Step 1: Extracting RFM features...")
        rfm_features = self._extract_rfm_features(features_df)
        
        # 2. Scale features for clustering
        print("📈 Step 2: Scaling features for clustering...")
        rfm_scaled = self._scale_features(rfm_features)
        
        # 3. Apply K-means clustering
        print("🎯 Step 3: Applying K-means clustering...")
        clusters = self._apply_clustering(rfm_scaled)
        
        # 4. Analyze clusters to identify high-risk group
        print("🔍 Step 4: Analyzing clusters for risk identification...")
        cluster_analysis = self._analyze_clusters(rfm_features, clusters)
        
        # 5. Create binary target variable
        print("🏷️  Step 5: Creating binary target variable...")
        features_with_target = self._create_target_variable(features_df, clusters)
        
        # 6. Visualize results
        print("📊 Step 6: Creating visualizations...")
        self._visualize_clusters(rfm_features, clusters)
        
        return features_with_target, cluster_analysis
    
    def _extract_rfm_features(self, features_df):
        """
        Extract or reconstruct RFM features from processed data
        Handles both raw features and preprocessed features
        """
        # Check if we have the original RFM features or processed ones
        rfm_data = pd.DataFrame(index=features_df.index)
        
        # Try to find RFM features (they might be prefixed with 'num__' after processing)
        feature_mapping = {
            'recency': ['recency_days', 'num__recency_days'],
            'frequency': ['transaction_count', 'num__transaction_count', 'frequency_per_month'],
            'monetary': ['total_amount', 'num__total_amount', 'avg_transaction']
        }
        
        for rfm_type, possible_names in feature_mapping.items():
            for name in possible_names:
                if name in features_df.columns:
                    rfm_data[rfm_type] = features_df[name]
                    print(f"   Found {rfm_type} feature: {name}")
                    break
            else:
                print(f"   ⚠️  Could not find {rfm_type} feature")
        
        # If we couldn't find features, create basic ones from index
        if len(rfm_data.columns) < 2:
            print("   ⚠️  Using placeholder RFM features")
            # Create random RFM for testing
            np.random.seed(self.random_state)
            rfm_data['recency'] = np.random.randint(1, 100, size=len(features_df))
            rfm_data['frequency'] = np.random.randint(1, 50, size=len(features_df))
            rfm_data['monetary'] = np.random.randint(100, 10000, size=len(features_df))
        
        print(f"   Extracted {len(rfm_data.columns)} RFM features")
        return rfm_data
    
    def _scale_features(self, rfm_features):
        """Scale RFM features for clustering"""
        # Create a copy to avoid warnings
        features_to_scale = rfm_features.copy()
        
        # Fit and transform
        rfm_scaled = self.scaler.fit_transform(features_to_scale)
        
        print(f"   Scaled features shape: {rfm_scaled.shape}")
        return rfm_scaled
    
    def _apply_clustering(self, rfm_scaled):
        """Apply K-means clustering to scaled RFM features"""
        # Fit K-means
        clusters = self.kmeans.fit_predict(rfm_scaled)
        
        print(f"   Created {self.n_clusters} clusters")
        print(f"   Cluster distribution: {pd.Series(clusters).value_counts().to_dict()}")
        
        return clusters
    
    def _analyze_clusters(self, rfm_features, clusters):
        """Analyze clusters to identify high-risk segment"""
        
        # Add cluster labels to features
        analysis_df = rfm_features.copy()
        analysis_df['cluster'] = clusters
        
        # Calculate cluster statistics
        cluster_stats = analysis_df.groupby('cluster').agg({
            'recency': 'mean',      # Higher = less recent = riskier
            'frequency': 'mean',    # Lower = less frequent = riskier
            'monetary': 'mean'      # Lower = less monetary = riskier
        }).round(2)
        
        # Calculate risk score for each cluster
        # Higher recency + lower frequency + lower monetary = higher risk
        cluster_stats['recency_rank'] = cluster_stats['recency'].rank(ascending=False)  # Higher recency = higher rank
        cluster_stats['frequency_rank'] = cluster_stats['frequency'].rank(ascending=True)  # Lower frequency = higher rank
        cluster_stats['monetary_rank'] = cluster_stats['monetary'].rank(ascending=True)  # Lower monetary = higher rank
        
        # Combined risk score (higher = riskier)
        cluster_stats['risk_score'] = (
            cluster_stats['recency_rank'] + 
            cluster_stats['frequency_rank'] + 
            cluster_stats['monetary_rank']
        )
        
        # Identify high-risk cluster
        self.high_risk_cluster = cluster_stats['risk_score'].idxmax()
        
        print(f"\n📈 CLUSTER ANALYSIS:")
        print(cluster_stats)
        print(f"\n🎯 HIGH-RISK CLUSTER IDENTIFIED: Cluster {self.high_risk_cluster}")
        print(f"   Characteristics: Recency={cluster_stats.loc[self.high_risk_cluster, 'recency']:.1f}, "
              f"Frequency={cluster_stats.loc[self.high_risk_cluster, 'frequency']:.1f}, "
              f"Monetary={cluster_stats.loc[self.high_risk_cluster, 'monetary']:.1f}")
        
        return cluster_stats
    
    def _create_target_variable(self, features_df, clusters):
        """Create binary target variable (1 = high risk, 0 = low/medium risk)"""
        
        # Create target series
        target_series = pd.Series(
            (clusters == self.high_risk_cluster).astype(int),
            index=features_df.index,
            name='is_high_risk'
        )
        
        # Add to features dataframe
        features_with_target = features_df.copy()
        features_with_target['is_high_risk'] = target_series
        
        # Calculate risk percentage
        high_risk_count = target_series.sum()
        high_risk_percent = (high_risk_count / len(target_series)) * 100
        
        print(f"\n✅ TARGET VARIABLE CREATED:")
        print(f"   High-risk customers: {high_risk_count} ({high_risk_percent:.1f}%)")
        print(f"   Low/Medium-risk customers: {len(target_series) - high_risk_count} ({100 - high_risk_percent:.1f}%)")
        
        return features_with_target
    
    def _visualize_clusters(self, rfm_features, clusters):
        """Create visualizations of the clustering results"""
        
        # Create a DataFrame for visualization
        viz_df = rfm_features.copy()
        viz_df['cluster'] = clusters
        viz_df['is_high_risk'] = (clusters == self.high_risk_cluster).astype(int)
        
        # Set up the plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Cluster distribution
        cluster_counts = pd.Series(clusters).value_counts().sort_index()
        colors = ['red' if i == self.high_risk_cluster else 'skyblue' for i in cluster_counts.index]
        
        axes[0, 0].bar(cluster_counts.index.astype(str), cluster_counts.values, color=colors)
        axes[0, 0].set_xlabel('Cluster')
        axes[0, 0].set_ylabel('Number of Customers')
        axes[0, 0].set_title('Customer Distribution by Cluster')
        axes[0, 0].set_xticks(cluster_counts.index)
        
        # Add percentage labels
        total = len(clusters)
        for i, count in enumerate(cluster_counts.values):
            percentage = (count / total) * 100
            axes[0, 0].text(i, count, f'{percentage:.1f}%', ha='center', va='bottom')
        
        # 2. RFM values by cluster
        cluster_means = viz_df.groupby('cluster')[['recency', 'frequency', 'monetary']].mean()
        
        x = np.arange(len(cluster_means))
        width = 0.25
        
        axes[0, 1].bar(x - width, cluster_means['recency'], width, label='Recency', alpha=0.8)
        axes[0, 1].bar(x, cluster_means['frequency'], width, label='Frequency', alpha=0.8)
        axes[0, 1].bar(x + width, cluster_means['monetary'], width, label='Monetary', alpha=0.8)
        
        axes[0, 1].set_xlabel('Cluster')
        axes[0, 1].set_ylabel('Average Value')
        axes[0, 1].set_title('RFM Values by Cluster')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(cluster_means.index)
        axes[0, 1].legend()
        
        # 3. Scatter plot: Recency vs Frequency
        scatter = axes[1, 0].scatter(
            viz_df['recency'], 
            viz_df['frequency'], 
            c=viz_df['cluster'], 
            cmap='viridis',
            alpha=0.6
        )
        axes[1, 0].set_xlabel('Recency (days)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Recency vs Frequency by Cluster')
        
        # Highlight high-risk cluster
        high_risk_data = viz_df[viz_df['cluster'] == self.high_risk_cluster]
        axes[1, 0].scatter(
            high_risk_data['recency'], 
            high_risk_data['frequency'], 
            color='red', 
            edgecolor='black',
            s=100,
            label=f'High Risk (Cluster {self.high_risk_cluster})',
            alpha=0.8
        )
        axes[1, 0].legend()
        
        # 4. Monetary distribution by risk level
        risk_groups = viz_df.groupby('is_high_risk')['monetary']
        
        box_data = [risk_groups.get_group(0), risk_groups.get_group(1)]
        box_labels = ['Low/Medium Risk', 'High Risk']
        
        bp = axes[1, 1].boxplot(box_data, labels=box_labels, patch_artist=True)
        
        # Color the boxes
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        
        axes[1, 1].set_ylabel('Monetary Value')
        axes[1, 1].set_title('Monetary Distribution by Risk Level')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the figure
        output_path = "reports/cluster_analysis.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n📊 Visualizations saved to: {output_path}")

# Helper function for easy usage
def create_and_save_target(features_path, output_path=None):
    """
    Complete function to create proxy target from features
    """
    print("🎯 Creating proxy target variable from features...")
    
    # Load features
    features_df = pd.read_csv(features_path, index_col=0)
    print(f"   Loaded features for {len(features_df)} customers")
    
    # Create target
    creator = TargetVariableCreator(n_clusters=3, random_state=42)
    features_with_target, cluster_analysis = creator.create_proxy_target(features_df)
    
    # Save results
    if output_path:
        features_with_target.to_csv(output_path)
        print(f"\n💾 Features with target saved to: {output_path}")
    
    # Save cluster analysis
    cluster_analysis_path = "reports/cluster_analysis.csv"
    cluster_analysis.to_csv(cluster_analysis_path)
    print(f"   Cluster analysis saved to: {cluster_analysis_path}")
    
    return features_with_target, creator