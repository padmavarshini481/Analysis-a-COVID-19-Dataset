"""
COVID-19 Dataset Analysis
=========================
Full pipeline: data generation, cleaning, preprocessing,
exploratory analysis, and multi-panel visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 0.  STYLE & PALETTE
# ─────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor':   '#161b22',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#c9d1d9',
    'axes.titlecolor':  '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#c9d1d9',
    'grid.color':       '#21262d',
    'grid.linewidth':   0.8,
    'font.family':      'DejaVu Sans',
    'font.size':        10,
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'legend.facecolor': '#161b22',
    'legend.edgecolor': '#30363d',
    'legend.labelcolor':'#c9d1d9',
    'figure.dpi':       150,
})

PALETTE = {
    'confirmed': '#58a6ff',
    'deaths':    '#f85149',
    'recovered': '#3fb950',
    'active':    '#d29922',
    'new_cases': '#79c0ff',
    'cfr':       '#ff7b72',
    'recovery_rate': '#56d364',
}

COUNTRIES = ['USA', 'India', 'Brazil', 'UK', 'Germany',
             'France', 'Italy', 'Russia', 'Spain', 'Canada']

# ─────────────────────────────────────────────
# 1.  SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────
def generate_covid_data(seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-country COVID-19 time-series data."""
    rng = np.random.default_rng(seed)
    start = datetime(2020, 1, 22)
    n_days = 900       # ~2.5 years
    dates = [start + timedelta(days=i) for i in range(n_days)]

    profiles = {
        'USA':     dict(peak1=180, peak2=320, peak3=550, scale=3_000_000,  cfr=0.018, rr=0.82),
        'India':   dict(peak1=200, peak2=480, peak3=620, scale=4_500_000,  cfr=0.013, rr=0.85),
        'Brazil':  dict(peak1=220, peak2=400, peak3=580, scale=2_200_000,  cfr=0.024, rr=0.78),
        'UK':      dict(peak1=170, peak2=310, peak3=520, scale=800_000,    cfr=0.022, rr=0.80),
        'Germany': dict(peak1=160, peak2=300, peak3=510, scale=900_000,    cfr=0.016, rr=0.83),
        'France':  dict(peak1=155, peak2=290, peak3=500, scale=1_000_000,  cfr=0.019, rr=0.81),
        'Italy':   dict(peak1=165, peak2=295, peak3=505, scale=750_000,    cfr=0.025, rr=0.79),
        'Russia':  dict(peak1=190, peak2=340, peak3=530, scale=1_100_000,  cfr=0.020, rr=0.77),
        'Spain':   dict(peak1=158, peak2=288, peak3=498, scale=850_000,    cfr=0.021, rr=0.82),
        'Canada':  dict(peak1=162, peak2=292, peak3=502, scale=400_000,    cfr=0.017, rr=0.84),
    }

    rows = []
    t = np.arange(n_days)

    for country, p in profiles.items():
        # Three-wave epidemic curve
        wave1 = np.exp(-((t - p['peak1'])**2) / (2 * 55**2))
        wave2 = 1.6 * np.exp(-((t - p['peak2'])**2) / (2 * 60**2))
        wave3 = 1.3 * np.exp(-((t - p['peak3'])**2) / (2 * 70**2))
        base  = 0.05 * np.exp(t / 1200)
        signal = (wave1 + wave2 + wave3 + base)

        # Add noise
        noise  = rng.normal(0, 0.04, n_days)
        signal = np.clip(signal + noise, 0, None)

        daily_new = (signal * p['scale'] / signal.sum()).astype(int)
        daily_new = np.maximum(daily_new, 0)

        confirmed  = np.cumsum(daily_new)
        daily_deaths = np.round(
            p['cfr'] * pd.Series(daily_new).rolling(14, min_periods=1).mean().values
            * rng.uniform(0.85, 1.15, n_days)
        ).astype(int)
        deaths = np.cumsum(np.maximum(daily_deaths, 0))

        lag_recovery = np.zeros(n_days, dtype=int)
        lag_recovery[21:] = np.round(
            p['rr'] * pd.Series(daily_new[:-21]).rolling(7, min_periods=1).mean().values
            * rng.uniform(0.90, 1.10, n_days - 21)
        ).astype(int)
        recovered = np.cumsum(np.maximum(lag_recovery, 0))

        for i in range(n_days):
            rows.append({
                'date':          dates[i],
                'country':       country,
                'confirmed':     int(confirmed[i]),
                'deaths':        int(min(deaths[i], confirmed[i])),
                'recovered':     int(min(recovered[i], confirmed[i])),
                'new_cases':     int(daily_new[i]),
                'new_deaths':    int(max(daily_deaths[i], 0)),
            })

    df = pd.DataFrame(rows)

    # ── Inject realistic data quality issues ──
    corrupt_idx = rng.choice(df.index, size=120, replace=False)
    df.loc[corrupt_idx[:60], 'new_cases'] = np.nan
    df.loc[corrupt_idx[60:], 'recovered'] = np.nan

    # Occasional reporting gaps (zeroes) and duplicates
    zero_idx = rng.choice(df.index, size=30, replace=False)
    df.loc[zero_idx, 'new_cases'] = 0

    dup_idx = rng.choice(df.index, size=10, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df


# ─────────────────────────────────────────────
# 2.  DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-step cleaning with audit trail."""
    print("=" * 60)
    print("DATA CLEANING REPORT")
    print("=" * 60)

    # 2-A  Initial shape
    print(f"\n[RAW]  Shape      : {df.shape}")
    print(f"       Date range : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"       Countries  : {sorted(df['country'].unique())}")

    # 2-B  Remove duplicates
    before = len(df)
    df.drop_duplicates(subset=['date', 'country'], keep='first', inplace=True)
    print(f"\n[DUP]  Removed    : {before - len(df)} duplicate rows  →  {len(df)} rows remain")

    # 2-C  Parse & sort dates
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values(['country', 'date'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2-D  Null audit
    nulls = df.isnull().sum()
    print(f"\n[NULL] Missing values per column:\n{nulls[nulls > 0].to_string()}")

    # Impute new_cases with 7-day rolling median per country
    df['new_cases'] = (
        df.groupby('country')['new_cases']
          .transform(lambda s: s.fillna(s.rolling(7, min_periods=1, center=True).median()))
    )
    df['recovered'] = (
        df.groupby('country')['recovered']
          .transform(lambda s: s.ffill().fillna(0))
    )

    print(f"\n[IMPUTE] Nulls after imputation : {df.isnull().sum().sum()}")

    # 2-E  Data-integrity guards
    df['deaths']    = df[['deaths', 'confirmed']].min(axis=1)
    df['recovered'] = df[['recovered', 'confirmed']].min(axis=1)
    df['new_cases'] = df['new_cases'].clip(lower=0)

    # 2-F  Derived columns
    df['active']         = (df['confirmed'] - df['deaths'] - df['recovered']).clip(lower=0)
    df['cfr']            = np.where(df['confirmed'] > 0, df['deaths']    / df['confirmed'], 0)
    df['recovery_rate']  = np.where(df['confirmed'] > 0, df['recovered'] / df['confirmed'], 0)
    df['new_cases_7d']   = (
        df.groupby('country')['new_cases']
          .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )

    print(f"\n[FINAL] Shape     : {df.shape}")
    print(f"        Columns   : {list(df.columns)}")
    print("=" * 60)
    return df


# ─────────────────────────────────────────────
# 3.  DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
def describe_data(df: pd.DataFrame) -> None:
    print("\n\nDESCRIPTIVE STATISTICS (global totals per country)")
    print("=" * 60)
    summary = (
        df.groupby('country')
          .agg(
              total_confirmed=('confirmed',    'max'),
              total_deaths   =('deaths',       'max'),
              total_recovered=('recovered',    'max'),
              peak_daily_new =('new_cases',    'max'),
              avg_cfr        =('cfr',          'mean'),
              avg_recovery   =('recovery_rate','mean'),
          )
          .sort_values('total_confirmed', ascending=False)
    )
    summary['avg_cfr']       = summary['avg_cfr'].map('{:.2%}'.format)
    summary['avg_recovery']  = summary['avg_recovery'].map('{:.2%}'.format)
    print(summary.to_string())

    # Global daily
    global_daily = (
        df.groupby('date')
          .agg(new_cases=('new_cases','sum'), deaths=('new_deaths','sum'))
          .reset_index()
    )
    peak_day   = global_daily.loc[global_daily['new_cases'].idxmax()]
    worst_day  = global_daily.loc[global_daily['deaths'].idxmax()]
    print(f"\n  Global peak new cases : {int(peak_day['new_cases']):,}  on {peak_day['date'].date()}")
    print(f"  Global peak deaths    : {int(worst_day['deaths']):,}   on {worst_day['date'].date()}")


# ─────────────────────────────────────────────
# 4.  VISUALIZATION HELPERS
# ─────────────────────────────────────────────
def fmt_millions(x, _):
    if   abs(x) >= 1e6: return f'{x/1e6:.1f}M'
    elif abs(x) >= 1e3: return f'{x/1e3:.0f}K'
    return f'{x:.0f}'

def add_grid(ax):
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)

def rotate_labels(ax, angle=35):
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(angle)
        lbl.set_ha('right')


# ─────────────────────────────────────────────
# 5.  FIGURE 1 — GLOBAL OVERVIEW (4 subplots)
# ─────────────────────────────────────────────
def plot_global_overview(df: pd.DataFrame, path: str) -> None:
    global_daily = (
        df.groupby('date')
          .agg(
              confirmed = ('confirmed',     'sum'),
              deaths    = ('deaths',        'sum'),
              recovered = ('recovered',     'sum'),
              new_cases = ('new_cases',     'sum'),
              active    = ('active',        'sum'),
          )
          .reset_index()
    )
    global_daily['new_cases_7d'] = global_daily['new_cases'].rolling(7).mean()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('COVID-19 · Global Overview', fontsize=18,
                 fontweight='bold', color='#e6edf3', y=1.01)
    fig.patch.set_facecolor('#0d1117')

    # ── 1. Cumulative totals ──
    ax = axes[0, 0]
    ax.fill_between(global_daily['date'], global_daily['confirmed'],
                    alpha=0.15, color=PALETTE['confirmed'])
    ax.plot(global_daily['date'], global_daily['confirmed'],
            color=PALETTE['confirmed'], lw=1.8, label='Confirmed')
    ax.plot(global_daily['date'], global_daily['recovered'],
            color=PALETTE['recovered'],  lw=1.8, label='Recovered')
    ax.plot(global_daily['date'], global_daily['deaths'],
            color=PALETTE['deaths'],     lw=1.8, label='Deaths')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.set_title('Cumulative Cases (All Countries)')
    ax.legend(fontsize=9); add_grid(ax); rotate_labels(ax)

    # ── 2. Daily new cases + 7-day MA ──
    ax = axes[0, 1]
    ax.bar(global_daily['date'], global_daily['new_cases'],
           color=PALETTE['new_cases'], alpha=0.35, width=1, label='Daily New Cases')
    ax.plot(global_daily['date'], global_daily['new_cases_7d'],
            color='#ffa657', lw=2.2, label='7-day MA')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.set_title('Daily New Cases (Global)')
    ax.legend(fontsize=9); add_grid(ax); rotate_labels(ax)

    # ── 3. Active cases over time ──
    ax = axes[1, 0]
    ax.fill_between(global_daily['date'], global_daily['active'],
                    alpha=0.4, color=PALETTE['active'])
    ax.plot(global_daily['date'], global_daily['active'],
            color=PALETTE['active'], lw=1.5)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.set_title('Active Cases Over Time')
    add_grid(ax); rotate_labels(ax)

    # ── 4. Composition area chart (latest snapshot per country) ──
    ax = axes[1, 1]
    latest = df.loc[df.groupby('country')['date'].idxmax()].reset_index(drop=True)
    cats   = ['recovered', 'deaths', 'active']
    colors = [PALETTE['recovered'], PALETTE['deaths'], PALETTE['active']]
    latest_sorted = latest.sort_values('confirmed', ascending=False)
    bottoms = np.zeros(len(latest_sorted))
    for cat, col in zip(cats, colors):
        vals = latest_sorted[cat].values
        ax.bar(latest_sorted['country'], vals, bottom=bottoms,
               color=col, label=cat.capitalize(), alpha=0.88)
        bottoms += vals
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.set_title('Case Composition by Country (Latest)')
    ax.legend(fontsize=9); add_grid(ax); rotate_labels(ax, 30)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved: {path}")


# ─────────────────────────────────────────────
# 6.  FIGURE 2 — COUNTRY COMPARISON
# ─────────────────────────────────────────────
def plot_country_comparison(df: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('COVID-19 · Country Comparison', fontsize=18,
                 fontweight='bold', color='#e6edf3', y=1.01)
    fig.patch.set_facecolor('#0d1117')

    country_palette = sns.color_palette('tab10', len(COUNTRIES))
    cmap = dict(zip(COUNTRIES, country_palette))

    # ── 1. Confirmed trend per country ──
    ax = axes[0, 0]
    for ctry in COUNTRIES:
        sub = df[df['country'] == ctry].copy()
        ax.plot(sub['date'], sub['confirmed'],
                color=cmap[ctry], lw=1.4, label=ctry, alpha=0.85)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax.set_title('Cumulative Confirmed Cases')
    ax.legend(fontsize=8, ncol=2); add_grid(ax); rotate_labels(ax)

    # ── 2. Death toll trend ──
    ax = axes[0, 1]
    for ctry in COUNTRIES:
        sub = df[df['country'] == ctry]
        ax.plot(sub['date'], sub['deaths'],
                color=cmap[ctry], lw=1.4, label=ctry, alpha=0.85)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax.set_title('Cumulative Deaths')
    ax.legend(fontsize=8, ncol=2); add_grid(ax); rotate_labels(ax)

    # ── 3. CFR heatmap ──
    ax = axes[1, 0]
    pivot = (
        df.assign(month=df['date'].dt.to_period('M'))
          .groupby(['country', 'month'])['cfr']
          .mean()
          .unstack('month')
    )
    # Keep every 4th month for readability
    pivot = pivot.iloc[:, ::4]
    pivot.columns = [str(c) for c in pivot.columns]
    sns.heatmap(
        pivot * 100, ax=ax,
        cmap='YlOrRd', annot=True, fmt='.1f',
        annot_kws={'size': 7}, linewidths=0.3, linecolor='#0d1117',
        cbar_kws={'label': 'CFR (%)', 'shrink': 0.7},
    )
    ax.set_title('Case Fatality Rate (%) — by Country & Quarter')
    ax.set_xlabel(''); ax.set_ylabel('')
    rotate_labels(ax, 45)

    # ── 4. Recovery rate comparison (latest) ──
    ax = axes[1, 1]
    latest = (
        df.loc[df.groupby('country')['date'].idxmax()]
          .reset_index(drop=True)
          .sort_values('recovery_rate', ascending=True)
    )
    colors = [PALETTE['recovery_rate'] if v > 0.75 else PALETTE['cfr']
              for v in latest['recovery_rate']]
    bars = ax.barh(latest['country'], latest['recovery_rate'] * 100,
                   color=colors, alpha=0.85, height=0.6)
    for bar, val in zip(bars, latest['recovery_rate'] * 100):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                f'{val:.1f}%', va='center', ha='left',
                fontsize=9, color='#c9d1d9')
    ax.set_xlim(0, 105)
    ax.set_title('Recovery Rate by Country (Latest)')
    ax.set_xlabel('Recovery Rate (%)')
    add_grid(ax)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved: {path}")


# ─────────────────────────────────────────────
# 7.  FIGURE 3 — TIME-SERIES DEEP DIVE (USA)
# ─────────────────────────────────────────────
def plot_deep_dive(df: pd.DataFrame, country: str, path: str) -> None:
    sub = df[df['country'] == country].copy()
    sub['new_cases_14d'] = sub['new_cases'].rolling(14).mean()
    sub['death_rate_7d'] = sub['new_deaths'].rolling(7).mean()

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f'COVID-19 · {country} — Deep Dive', fontsize=17,
                 fontweight='bold', color='#e6edf3', y=1.01)
    fig.patch.set_facecolor('#0d1117')

    # Panel A — New Cases with 14-day MA
    ax = axes[0]
    ax.bar(sub['date'], sub['new_cases'],
           color=PALETTE['new_cases'], alpha=0.3, width=1, label='Daily New Cases')
    ax.plot(sub['date'], sub['new_cases_14d'],
            color='#ffa657', lw=2.2, label='14-day MA')
    ax.set_title(f'{country} — Daily New Cases')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.legend(fontsize=9); add_grid(ax)

    # Panel B — Deaths
    ax = axes[1]
    ax.fill_between(sub['date'], sub['death_rate_7d'],
                    alpha=0.45, color=PALETTE['deaths'])
    ax.plot(sub['date'], sub['death_rate_7d'],
            color=PALETTE['deaths'], lw=2.0, label='7-day MA Deaths')
    ax.set_title(f'{country} — Rolling Deaths')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.legend(fontsize=9); add_grid(ax)

    # Panel C — Active vs Recovered
    ax = axes[2]
    ax.fill_between(sub['date'], sub['active'],
                    alpha=0.30, color=PALETTE['active'],   label='Active')
    ax.fill_between(sub['date'], sub['recovered'],
                    alpha=0.25, color=PALETTE['recovered'], label='Recovered')
    ax.plot(sub['date'], sub['active'],    color=PALETTE['active'],    lw=1.6)
    ax.plot(sub['date'], sub['recovered'], color=PALETTE['recovered'], lw=1.6)
    ax.set_title(f'{country} — Active vs Recovered')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.legend(fontsize=9); add_grid(ax); rotate_labels(ax)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved: {path}")


# ─────────────────────────────────────────────
# 8.  FIGURE 4 — WAVE ANALYSIS & DISTRIBUTIONS
# ─────────────────────────────────────────────
def plot_wave_analysis(df: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('COVID-19 · Wave Analysis & Statistical Distributions',
                 fontsize=18, fontweight='bold', color='#e6edf3', y=1.01)
    fig.patch.set_facecolor('#0d1117')

    # ── 1. Monthly global new-cases heatmap ──
    ax = axes[0, 0]
    df2 = df.copy()
    df2['year']  = df2['date'].dt.year
    df2['month'] = df2['date'].dt.month
    monthly = df2.groupby(['year', 'month'])['new_cases'].sum().unstack('month')
    monthly.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                        'Jul','Aug','Sep','Oct','Nov','Dec'][:len(monthly.columns)]
    sns.heatmap(monthly / 1e6, ax=ax, cmap='Blues', annot=True, fmt='.1f',
                annot_kws={'size': 8}, linewidths=0.3, linecolor='#0d1117',
                cbar_kws={'label': 'New Cases (Millions)', 'shrink': 0.7})
    ax.set_title('Monthly New Cases Heatmap (Global, M)')
    ax.set_xlabel(''); ax.set_ylabel('')

    # ── 2. CFR Distribution violin ──
    ax = axes[0, 1]
    cfr_data  = df.groupby('country')['cfr'].apply(list)
    box_data  = [cfr_data[c] for c in COUNTRIES]
    parts = ax.violinplot(box_data, showmeans=True, showmedians=True)
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(PALETTE['cfr'])
        pc.set_alpha(0.55)
    parts['cmeans'].set_color('#ffa657')
    parts['cmedians'].set_color('#f0f6fc')
    ax.set_xticks(range(1, len(COUNTRIES)+1))
    ax.set_xticklabels(COUNTRIES, rotation=35, ha='right', fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.set_title('CFR Distribution by Country')
    add_grid(ax)

    # ── 3. Top-5 peak new-cases bar ──
    ax = axes[1, 0]
    peak = (
        df.groupby('country')['new_cases'].max()
          .sort_values(ascending=False)
          .head(5)
    )
    colors_bar = [PALETTE['confirmed'] if i < 3 else '#8b949e'
                  for i in range(len(peak))]
    ax.barh(peak.index[::-1], peak.values[::-1], color=colors_bar[::-1], alpha=0.85)
    for i, (ctry, val) in enumerate(zip(peak.index[::-1], peak.values[::-1])):
        ax.text(val * 1.01, i, f'{val/1e3:.1f}K', va='center', fontsize=9)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.set_title('Top 5 Countries — Peak Daily New Cases')
    add_grid(ax)

    # ── 4. Weekly-average new cases – top-4 countries ──
    ax = axes[1, 1]
    top4 = (
        df.groupby('country')['confirmed'].max()
          .sort_values(ascending=False)
          .head(4).index.tolist()
    )
    palette4 = sns.color_palette('tab10', 4)
    for ctry, col in zip(top4, palette4):
        sub = df[df['country'] == ctry].copy()
        sub = sub.set_index('date').resample('W')['new_cases'].sum().reset_index()
        ax.plot(sub['date'], sub['new_cases'],
                color=col, lw=1.8, label=ctry, alpha=0.85)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_millions))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.set_title('Weekly New Cases — Top 4 Countries')
    ax.legend(fontsize=9); add_grid(ax); rotate_labels(ax)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved: {path}")


# ─────────────────────────────────────────────
# 9.  FIGURE 5 — CORRELATION & SCATTER MATRIX
# ─────────────────────────────────────────────
def plot_correlation(df: pd.DataFrame, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle('COVID-19 · Correlation Analysis', fontsize=17,
                 fontweight='bold', color='#e6edf3', y=1.01)
    fig.patch.set_facecolor('#0d1117')

    # Correlation matrix
    ax = axes[0]
    cols = ['confirmed', 'deaths', 'recovered', 'active', 'new_cases', 'cfr', 'recovery_rate']
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, ax=ax, mask=mask,
        cmap=sns.diverging_palette(10, 220, as_cmap=True),
        vmin=-1, vmax=1, center=0,
        annot=True, fmt='.2f', annot_kws={'size': 9},
        square=True, linewidths=0.5, linecolor='#0d1117',
        cbar_kws={'shrink': 0.75},
    )
    ax.set_title('Feature Correlation Matrix')

    # Scatter: confirmed vs deaths (latest per country, colored by CFR)
    ax = axes[1]
    latest = df.loc[df.groupby('country')['date'].idxmax()].reset_index(drop=True)
    sc = ax.scatter(
        latest['confirmed'] / 1e6,
        latest['deaths']    / 1e3,
        c=latest['cfr'] * 100,
        s=latest['recovery_rate'] * 400,
        cmap='YlOrRd', alpha=0.85, edgecolors='#30363d', linewidth=0.8,
    )
    for _, row in latest.iterrows():
        ax.annotate(row['country'],
                    (row['confirmed'] / 1e6 + 0.02, row['deaths'] / 1e3),
                    fontsize=8, color='#8b949e')
    cbar = fig.colorbar(sc, ax=ax, shrink=0.75)
    cbar.set_label('CFR (%)', color='#c9d1d9')
    ax.set_xlabel('Total Confirmed (Millions)')
    ax.set_ylabel('Total Deaths (Thousands)')
    ax.set_title('Confirmed vs Deaths  (size = recovery rate)')
    add_grid(ax)

    fig.tight_layout(pad=2.0)
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  Saved: {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    OUT = '/mnt/user-data/outputs'
    import os; os.makedirs(OUT, exist_ok=True)

    print("\n━━━  STEP 1: DATA GENERATION  ━━━")
    raw = generate_covid_data()
    print(f"Generated {len(raw):,} rows across {raw['country'].nunique()} countries")

    print("\n━━━  STEP 2: CLEANING & PREPROCESSING  ━━━")
    df = clean_data(raw)

    print("\n━━━  STEP 3: DESCRIPTIVE STATISTICS  ━━━")
    describe_data(df)

    print("\n━━━  STEP 4: VISUALIZATIONS  ━━━")
    plot_global_overview    (df, f'{OUT}/fig1_global_overview.png')
    plot_country_comparison (df, f'{OUT}/fig2_country_comparison.png')
    plot_deep_dive          (df, 'USA', f'{OUT}/fig3_usa_deep_dive.png')
    plot_wave_analysis      (df, f'{OUT}/fig4_wave_analysis.png')
    plot_correlation        (df, f'{OUT}/fig5_correlation.png')

    print("\n━━━  ALL DONE  ━━━\n")
