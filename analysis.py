"""
Bangladesh E-Commerce Sales EDA & Customer Segmentation
Author  : Nishat Tasnim
Dataset : Online Retail II — UCI ML Repository
GitHub  : https://github.com/nishatasnim
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings, os

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────
ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FIG_DIR = os.path.join(ROOT, 'outputs', 'figures')
REP_DIR = os.path.join(ROOT, 'outputs', 'reports')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REP_DIR, exist_ok=True)

# ── Dark theme ─────────────────────────────────────────────────
PALETTE = ['#4f8ef7','#10b981','#f59e0b','#ef4444',
           '#a78bfa','#06b6d4','#f97316','#ec4899']
sns.set_theme(style='darkgrid')
plt.rcParams.update({
    'figure.facecolor':'#0f1117','axes.facecolor':'#16191f',
    'axes.edgecolor':'#2a2d35','axes.labelcolor':'#f0f0f0',
    'text.color':'#f0f0f0','xtick.color':'#8b8fa8','ytick.color':'#8b8fa8',
    'grid.color':'#2a2d35','grid.linestyle':'--','grid.alpha':0.5,
    'font.family':'sans-serif','font.size':11,
    'axes.titlesize':13,'axes.titleweight':'bold','axes.titlepad':14,
})

def savefig(name):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=plt.rcParams['figure.facecolor'])
    plt.close()
    print(f"    saved → {name}")


# ══════════════════════════════════════════════════════════════
# 1  LOAD
# ══════════════════════════════════════════════════════════════
def load_data():
    print("\n[1/6] Loading dataset …")
    path = os.path.join(ROOT, 'data', 'online_retail.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(
            "\n  Dataset not found!\n"
            "  Run:  python src/download_data.py\n"
            "  Or download manually — see README.md → Setup → Step 3"
        )
    df = pd.read_csv(path, encoding='ISO-8859-1', low_memory=False)
    print(f"    Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ══════════════════════════════════════════════════════════════
# 2  CLEAN
# ══════════════════════════════════════════════════════════════
def clean_data(df):
    print("\n[2/6] Cleaning …")
    before = len(df)
    df.columns = [c.strip() for c in df.columns]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Unify CustomerID column name (differs between dataset versions)
    if 'Customer ID' in df.columns:
        df = df.rename(columns={'Customer ID': 'CustomerID'})

    df = df.dropna(subset=['CustomerID'])
    df['CustomerID'] = df['CustomerID'].astype(int)

    # Remove cancellations
    df = df[~df['Invoice'].astype(str).str.startswith('C')]

    # Positive quantity & price only
    df = df[df['Quantity'] > 0]
    df = df[df['Price'] > 0]

    # Remove non-product stock codes
    bad = {'POST','D','M','BANK CHARGES','PADS','DOT','CRUK','C2','AMAZONFEE'}
    df = df[~df['StockCode'].astype(str).str.upper().isin(bad)]

    # Feature engineering
    df['Revenue']    = df['Quantity'] * df['Price']
    df['Year']       = df['InvoiceDate'].dt.year
    df['Month']      = df['InvoiceDate'].dt.month
    df['MonthName']  = df['InvoiceDate'].dt.strftime('%b')
    df['Hour']       = df['InvoiceDate'].dt.hour
    df['DayOfWeek']  = df['InvoiceDate'].dt.day_name()

    print(f"    Removed {before-len(df):,} rows  |  clean rows: {len(df):,}")
    print(f"    Date range: {df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}")
    print(f"    Unique customers: {df['CustomerID'].nunique():,}")
    print(f"    Unique products : {df['StockCode'].nunique():,}")
    return df


# ══════════════════════════════════════════════════════════════
# 3  EDA
# ══════════════════════════════════════════════════════════════
def run_eda(df):
    print("\n[3/6] EDA & visualisations …")

    # 3a — Monthly Revenue
    monthly = (df.groupby(['Year','Month'])['Revenue']
                 .sum().reset_index()
                 .sort_values(['Year','Month']))
    monthly['Period'] = (monthly['Year'].astype(str) + '-'
                         + monthly['Month'].astype(str).str.zfill(2))

    fig, ax = plt.subplots(figsize=(13,5))
    ax.fill_between(monthly['Period'], monthly['Revenue']/1e3, alpha=0.15, color=PALETTE[0])
    ax.plot(monthly['Period'], monthly['Revenue']/1e3,
            color=PALETTE[0], lw=2.4, marker='o', ms=5)
    ax.set_title('Monthly Revenue Trend  (£ thousands)')
    ax.set_xlabel('Period'); ax.set_ylabel('Revenue (£k)')
    plt.xticks(rotation=45, ha='right')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'£{x:,.0f}k'))
    plt.tight_layout(); savefig('01_monthly_revenue.png')

    # 3b — Top 10 Countries
    top_c = df.groupby('Country')['Revenue'].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10,6))
    colors = PALETTE[:len(top_c)]
    bars = ax.barh(top_c.index[::-1], top_c.values[::-1]/1e3,
                   color=colors[::-1], edgecolor='none', height=0.65)
    ax.set_title('Top 10 Countries by Revenue')
    ax.set_xlabel('Revenue (£k)')
    for bar, val in zip(bars, top_c.values[::-1]):
        ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                f'£{val/1e3:,.0f}k', va='center', fontsize=9, color='#8b8fa8')
    plt.tight_layout(); savefig('02_top_countries.png')

    # 3c — Top 10 Products
    top_p = (df.groupby('Description')['Revenue']
               .sum().sort_values(ascending=False).head(10))
    fig, ax = plt.subplots(figsize=(11,6))
    ax.barh([d[:40]+'…' if len(str(d))>40 else str(d) for d in top_p.index[::-1]],
            top_p.values[::-1]/1e3, color=PALETTE[1], edgecolor='none', height=0.65)
    ax.set_title('Top 10 Products by Revenue')
    ax.set_xlabel('Revenue (£k)')
    plt.tight_layout(); savefig('03_top_products.png')

    # 3d — Orders by Day of Week
    dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    dow = df.groupby('DayOfWeek')['Invoice'].nunique().reindex(dow_order)
    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(dow.index, dow.values, color=PALETTE[2], edgecolor='none', width=0.6)
    ax.set_title('Orders by Day of Week')
    ax.set_ylabel('Unique Invoices'); ax.set_xlabel('Day')
    for i,v in enumerate(dow.values):
        if not np.isnan(v):
            ax.text(i, v+5, f'{int(v):,}', ha='center', fontsize=9, color='#8b8fa8')
    plt.tight_layout(); savefig('04_orders_by_day.png')

    # 3e — Revenue by Hour
    hourly = df.groupby('Hour')['Revenue'].sum()/1e3
    fig, ax = plt.subplots(figsize=(11,5))
    ax.fill_between(hourly.index, hourly.values, alpha=0.2, color=PALETTE[4])
    ax.plot(hourly.index, hourly.values, color=PALETTE[4], lw=2.2, marker='o', ms=4)
    ax.set_title('Revenue by Hour of Day')
    ax.set_xlabel('Hour (24h)'); ax.set_ylabel('Revenue (£k)')
    ax.set_xticks(range(0,24))
    plt.tight_layout(); savefig('05_revenue_by_hour.png')

    # 3f — Revenue distribution (log scale)
    fig, ax = plt.subplots(figsize=(9,5))
    cust_rev = df.groupby('CustomerID')['Revenue'].sum()
    ax.hist(np.log1p(cust_rev), bins=50, color=PALETTE[5], edgecolor='none', alpha=0.85)
    ax.set_title('Customer Revenue Distribution  (log scale)')
    ax.set_xlabel('log(1 + Revenue £)'); ax.set_ylabel('Count')
    plt.tight_layout(); savefig('06_revenue_distribution.png')

    print(f"    6 EDA plots saved")
    return monthly, top_c


# ══════════════════════════════════════════════════════════════
# 4  RFM
# ══════════════════════════════════════════════════════════════
def compute_rfm(df):
    print("\n[4/6] RFM Analysis …")
    snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('CustomerID').agg(
        Recency   = ('InvoiceDate', lambda x: (snapshot - x.max()).days),
        Frequency = ('Invoice',     'nunique'),
        Monetary  = ('Revenue',     'sum'),
    ).reset_index()

    rfm['R'] = pd.qcut(rfm['Recency'],                              q=5, labels=[5,4,3,2,1]).astype(int)
    rfm['F'] = pd.qcut(rfm['Frequency'].rank(method='first'),       q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['M'] = pd.qcut(rfm['Monetary'].rank(method='first'),        q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['RFM_Score'] = rfm['R'] + rfm['F'] + rfm['M']

    def segment(row):
        r,f,m = row['R'], row['F'], row['M']
        if r>=4 and f>=4 and m>=4:  return 'Champions'
        elif r>=3 and f>=3:          return 'Loyal Customers'
        elif r>=4 and f<=2:          return 'New Customers'
        elif r<=2 and f>=3:          return 'At Risk'
        elif r<=2 and f<=2:          return 'Lost'
        else:                        return 'Potential Loyalists'

    rfm['Segment'] = rfm.apply(segment, axis=1)

    print(f"    Customers analysed: {len(rfm):,}")
    seg_counts = rfm['Segment'].value_counts()
    for seg,cnt in seg_counts.items():
        print(f"      {seg:<22} {cnt:>5,}  ({cnt/len(rfm)*100:.1f}%)")

    # Plot
    fig, axes = plt.subplots(1,2, figsize=(14,6))
    seg_rev = rfm.groupby('Segment')['Monetary'].sum().sort_values(ascending=False)
    axes[0].bar(seg_rev.index, seg_rev.values/1e3, color=PALETTE[:len(seg_rev)], edgecolor='none', width=0.6)
    axes[0].set_title('Revenue by Segment'); axes[0].set_ylabel('Revenue (£k)')
    axes[0].tick_params(axis='x', rotation=30)

    axes[1].pie(seg_counts.values, labels=seg_counts.index,
                colors=PALETTE[:len(seg_counts)], autopct='%1.1f%%', startangle=140,
                textprops={'color':'#f0f0f0','fontsize':9},
                wedgeprops={'edgecolor':'#0f1117','linewidth':1.5})
    axes[1].set_title('Segment Distribution')
    plt.tight_layout(); savefig('07_rfm_segments.png')

    return rfm


# ══════════════════════════════════════════════════════════════
# 5  K-MEANS
# ══════════════════════════════════════════════════════════════
def run_kmeans(rfm):
    print("\n[5/6] K-Means Clustering …")
    features = rfm[['Recency','Frequency','Monetary']].copy()
    features['Frequency'] = np.log1p(features['Frequency'])
    features['Monetary']  = np.log1p(features['Monetary'])

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    inertias, sil = [], []
    K_range = range(2,9)
    for k in K_range:
        km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        km.fit(X)
        inertias.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))

    fig, axes = plt.subplots(1,2, figsize=(13,5))
    axes[0].plot(K_range, inertias, color=PALETTE[0], marker='o', lw=2)
    axes[0].set_title('Elbow Method'); axes[0].set_xlabel('k'); axes[0].set_ylabel('Inertia')
    axes[1].plot(K_range, sil, color=PALETTE[1], marker='s', lw=2)
    best_k = list(K_range)[sil.index(max(sil))]
    axes[1].axvline(best_k, color=PALETTE[3], ls='--', alpha=0.8, label=f'Best k={best_k}')
    axes[1].legend(); axes[1].set_title('Silhouette Score')
    axes[1].set_xlabel('k'); axes[1].set_ylabel('Score')
    plt.tight_layout(); savefig('08_elbow_silhouette.png')

    print(f"    Best k={best_k}  |  silhouette={max(sil):.3f}")
    final = KMeans(n_clusters=best_k, init='k-means++', n_init=10, random_state=42)
    rfm['Cluster'] = final.fit_predict(X)

    cluster_sum = rfm.groupby('Cluster').agg(
        Count        = ('CustomerID','count'),
        Avg_Recency  = ('Recency','mean'),
        Avg_Freq     = ('Frequency','mean'),
        Avg_Monetary = ('Monetary','mean'),
        Total_Rev    = ('Monetary','sum'),
    ).round(1)
    print("\n  Cluster Summary:\n", cluster_sum.to_string())

    # Scatter
    fig, ax = plt.subplots(figsize=(10,7))
    for c in sorted(rfm['Cluster'].unique()):
        sub = rfm[rfm['Cluster']==c]
        ax.scatter(sub['Recency'], np.log1p(sub['Monetary']),
                   label=f'Cluster {c}', alpha=0.5, s=16,
                   color=PALETTE[c%len(PALETTE)], edgecolors='none')
    ax.set_title('K-Means Clusters — Recency vs log(Monetary)')
    ax.set_xlabel('Recency (days)'); ax.set_ylabel('log(Monetary £)')
    ax.legend(title='Cluster', framealpha=0.3)
    plt.tight_layout(); savefig('09_cluster_scatter.png')

    return rfm, cluster_sum


# ══════════════════════════════════════════════════════════════
# 6  EXPORT
# ══════════════════════════════════════════════════════════════
def export_reports(df, rfm, cluster_sum):
    print("\n[6/6] Exporting reports …")
    rfm.to_csv(os.path.join(REP_DIR,'rfm_customers.csv'), index=False)
    cluster_sum.to_csv(os.path.join(REP_DIR,'cluster_summary.csv'))

    monthly = (df.groupby(['Year','Month'])['Revenue']
                 .sum().reset_index().sort_values(['Year','Month']))
    monthly.to_csv(os.path.join(REP_DIR,'monthly_revenue.csv'), index=False)

    top50 = (df.groupby(['StockCode','Description'])
               .agg(Total_Revenue=('Revenue','sum'), Units_Sold=('Quantity','sum'))
               .sort_values('Total_Revenue', ascending=False).head(50).reset_index())
    top50.to_csv(os.path.join(REP_DIR,'top_products.csv'), index=False)
    print("    rfm_customers.csv | cluster_summary.csv | monthly_revenue.csv | top_products.csv")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("="*56)
    print("  E-Commerce EDA & Customer Segmentation")
    print("  Author: Nishat Tasnim")
    print("="*56)
    df             = load_data()
    df             = clean_data(df)
    monthly, top_c = run_eda(df)
    rfm            = compute_rfm(df)
    rfm, cl_sum    = run_kmeans(rfm)
    export_reports(df, rfm, cl_sum)
    print("\n" + "="*56)
    print("  ✅  All done!")
    print("  📊  outputs/figures/  — 9 plots")
    print("  📄  outputs/reports/  — 4 CSV files")
    print("="*56)
