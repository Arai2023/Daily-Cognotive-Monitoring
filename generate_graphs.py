import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['lines.linewidth'] = 2.5
plt.rcParams['lines.markersize'] = 9

COLORS = {
    'Attention': '#3498DB',
    'Energy': '#2ECC71',
    'Motivation': '#E67E22',
    'Flow': '#9B59B6',
    'Participant 1': '#2E86AB',
    'Participant 2': '#F18F01',
    'Participant 3': '#C73E1D',
    'Dip line': '#E74C3C',
}

participant_names = {2: 'Participant 1', 3: 'Participant 2', 4: 'Participant 3'}
participant_colors = {'Participant 1': '#2E86AB', 'Participant 2': '#F18F01', 'Participant 3': '#C73E1D'}

print("="*60)
print("GENERATING ALL FIGURES FOR DIPLOMA")
print("="*60)

# Load data
print("\nLoading data...")
df_daily = pd.read_excel('Descriptive statistics.xlsx', sheet_name='Discreptive analysis')
df_daily.columns = ['Timestamp', 'Participant ID', 'Time Window', 'Attention', 
                    'Emotional Valence', 'Arousal', 'Motivation', 'Energy']

def extract_hour(tw):
    if pd.isna(tw):
        return None
    try:
        t = str(tw).strip()
        if '-' in t:
            start = t.split('-')[0].strip()
            return int(start.split(':')[0])
    except:
        return None
    return None

df_daily['Hour'] = df_daily['Time Window'].apply(extract_hour)
df_daily = df_daily.dropna(subset=['Hour'])
df_daily['Hour'] = df_daily['Hour'].astype(int)
for col in ['Attention', 'Energy', 'Motivation']:
    df_daily[col] = pd.to_numeric(df_daily[col], errors='coerce')
df_daily = df_daily.dropna(subset=['Attention', 'Energy', 'Motivation'])
df_daily['Participant'] = df_daily['Participant ID'].map(participant_names)

print(f"Loaded {len(df_daily)} records")

# Load Flow State
df_raw = pd.read_excel('Participant_Data.xlsx', sheet_name='Form Responses', header=None)
df_flow = pd.DataFrame()
df_flow['Participant ID'] = df_raw[2]
df_flow['Time Window'] = df_raw[4]
df_flow['Flow State'] = df_raw[18]
df_flow = df_flow.iloc[2:].reset_index(drop=True)
df_flow = df_flow.dropna(subset=['Participant ID', 'Time Window'])
df_flow['Participant ID'] = pd.to_numeric(df_flow['Participant ID'], errors='coerce')
df_flow = df_flow.dropna(subset=['Participant ID'])
df_flow['Flow'] = df_flow['Flow State'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
df_flow['Hour'] = df_flow['Time Window'].apply(extract_hour)
df_flow = df_flow.dropna(subset=['Hour'])
df_flow['Hour'] = df_flow['Hour'].astype(int)
df_flow['Participant'] = df_flow['Participant ID'].map(participant_names)
df_flow = df_flow.dropna(subset=['Participant'])
print(f"Loaded {len(df_flow)} Flow State records")

# Merge for correlations
df_corr = df_flow.merge(df_daily[['Time Window', 'Participant ID', 'Attention', 'Energy', 'Motivation']], 
                         on=['Time Window', 'Participant ID'], how='inner')
print(f"Correlations: {len(df_corr)} matching records")

# =========================================================
# FIGURE 4: Correlations
# =========================================================
print("\nCreating Figure 4: Correlations...")
fig1, axes = plt.subplots(1, 3, figsize=(15, 5))
fig1.suptitle('Figure 4: Correlations with Flow State', fontsize=16, fontweight='bold')

ax = axes[0]
sns.regplot(x=df_corr['Energy'], y=df_corr['Flow'], ax=ax,
            scatter_kws={'alpha':0.4, 'color': COLORS['Energy']},
            line_kws={'color': '#E74C3C', 'linewidth': 2.5})
r1 = df_corr['Energy'].corr(df_corr['Flow'])
ax.set_title(f'Flow vs Energy Level\nr = {r1:.2f}', fontsize=12, fontweight='bold')
ax.set_xlabel('Energy Level (0-100)', fontsize=11)
ax.set_ylabel('Flow State (0=No, 1=Yes)', fontsize=11)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

ax = axes[1]
sns.regplot(x=df_corr['Motivation'], y=df_corr['Flow'], ax=ax,
            scatter_kws={'alpha':0.4, 'color': COLORS['Motivation']},
            line_kws={'color': '#E74C3C', 'linewidth': 2.5})
r2 = df_corr['Motivation'].corr(df_corr['Flow'])
ax.set_title(f'Flow vs Motivation\nr = {r2:.2f}', fontsize=12, fontweight='bold')
ax.set_xlabel('Motivation (0-100)', fontsize=11)
ax.set_ylabel('Flow State (0=No, 1=Yes)', fontsize=11)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

ax = axes[2]
sns.regplot(x=df_corr['Attention'], y=df_corr['Flow'], ax=ax,
            scatter_kws={'alpha':0.4, 'color': COLORS['Attention']},
            line_kws={'color': '#E74C3C', 'linewidth': 2.5})
r3 = df_corr['Attention'].corr(df_corr['Flow'])
ax.set_title(f'Flow vs Attention/Focus\nr = {r3:.2f}', fontsize=12, fontweight='bold')
ax.set_xlabel('Attention/Focus (0-100)', fontsize=11)
ax.set_ylabel('Flow State (0=No, 1=Yes)', fontsize=11)
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Figure4_Correlations.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("   ✓ Figure4_Correlations.png")

# =========================================================
# FIGURE 5: Daily Dynamics (Attention, Energy, Motivation)
# =========================================================
print("\nCreating Figure 5: Daily Cognitive Dynamics...")
hourly_means = df_daily.groupby('Hour').agg({
    'Attention': 'mean',
    'Energy': 'mean',
    'Motivation': 'mean'
}).round(1)

fig2, ax = plt.subplots(figsize=(12, 7))
fig2.suptitle('Figure 5: Daily Cognitive Dynamics (9:00 - 15:00)', fontsize=16, fontweight='bold')

hours = sorted(hourly_means.index)
ax.plot(hours, hourly_means['Attention'], 'o-', color=COLORS['Attention'], linewidth=2.5, markersize=9, label='Attention/Focus')
ax.plot(hours, hourly_means['Energy'], 's-', color=COLORS['Energy'], linewidth=2.5, markersize=9, label='Energy Level')
ax.plot(hours, hourly_means['Motivation'], '^-', color=COLORS['Motivation'], linewidth=2.5, markersize=9, label='Motivation')

ax.axvline(x=13, color=COLORS['Dip line'], linestyle='--', linewidth=2.5, alpha=0.8, label='13:00 (Mid-day dip)')
ax.fill_between([12.5, 13.5], 0, 100, alpha=0.15, color=COLORS['Dip line'])

for h in hours:
    ax.text(h, hourly_means.loc[h, 'Attention'] + 3, f"{hourly_means.loc[h, 'Attention']:.0f}%", ha='center', fontsize=9)
    ax.text(h, hourly_means.loc[h, 'Energy'] - 5, f"{hourly_means.loc[h, 'Energy']:.0f}%", ha='center', fontsize=9)
    ax.text(h, hourly_means.loc[h, 'Motivation'] + 3, f"{hourly_means.loc[h, 'Motivation']:.0f}%", ha='center', fontsize=9)

ax.set_xlabel('Hour of Day', fontsize=13)
ax.set_ylabel('Mean Score (0-100)', fontsize=13)
ax.set_title('Attention, Energy, and Motivation Across the Day', fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 100)
ax.set_xlim(8.5, 15.5)
plt.tight_layout()
plt.savefig('Figure5_Daily_Dynamics.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("   ✓ Figure5_Daily_Dynamics.png")

# =========================================================
# FIGURE 5b: Flow Probability by Hour
# =========================================================
print("\nCreating Figure 5b: Flow State Probability...")
hourly_flow = df_flow.groupby('Hour')['Flow'].mean() * 100

fig3, ax = plt.subplots(figsize=(12, 6))
fig3.suptitle('Figure 5b: Flow State Probability Across the Day', fontsize=16, fontweight='bold')

hours_f = sorted(hourly_flow.index)
bars = ax.bar(hours_f, [hourly_flow[h] for h in hours_f], color=COLORS['Flow'], alpha=0.7, edgecolor='white', linewidth=2)

ax.axvline(x=13, color=COLORS['Dip line'], linestyle='--', linewidth=2.5, alpha=0.8, label='13:00 (Mid-day dip)')
ax.fill_between([12.5, 13.5], 0, 100, alpha=0.15, color=COLORS['Dip line'])

for bar, val in zip(bars, [hourly_flow[h] for h in hours_f]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3, f'{val:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xlabel('Hour of Day', fontsize=13)
ax.set_ylabel('Flow Probability (%)', fontsize=13)
ax.set_title('Flow State Probability by Hour', fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, 105)
ax.set_xlim(8.5, 15.5)
plt.tight_layout()
plt.savefig('Figure5b_Flow_Probability.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("   ✓ Figure5b_Flow_Probability.png")

# =========================================================
# FIGURE 6a: Energy Dynamics by Participant
# Colors: Participant 1 = Blue (#2E86AB), Participant 2 = Orange (#F18F01), Participant 3 = Red (#C73E1D)
# =========================================================
print("\nCreating Figure 6a: Energy Dynamics by Participant...")
print("   Participant 1 = Blue (#2E86AB)")
print("   Participant 2 = Orange (#F18F01)")
print("   Participant 3 = Red (#C73E1D)")

fig4, ax = plt.subplots(figsize=(12, 7))
fig4.suptitle('Figure 6a: Energy Level Dynamics by Participant', fontsize=16, fontweight='bold')

participants = ['Participant 1', 'Participant 2', 'Participant 3']
for p in participants:
    sub = df_daily[df_daily['Participant'] == p]
    if len(sub) > 0:
        hourly_energy = sub.groupby('Hour')['Energy'].mean()
        ax.plot(hourly_energy.index, hourly_energy.values, 'o-', 
                color=participant_colors[p], linewidth=2.5, markersize=9, label=f'{p} ({participant_colors[p]})')
        for h, val in hourly_energy.items():
            ax.text(h, val + 2, f'{val:.0f}', ha='center', fontsize=9, fontweight='bold')

ax.axvline(x=13, color=COLORS['Dip line'], linestyle='--', linewidth=2.5, alpha=0.7, label='13:00 (Mid-day dip)')
ax.fill_between([12.5, 13.5], 0, 100, alpha=0.15, color=COLORS['Dip line'])
ax.set_xlabel('Hour of Day', fontsize=13)
ax.set_ylabel('Mean Energy Level (0-100)', fontsize=13)
ax.set_title('Energy Level Dynamics by Participant', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 100)
ax.set_xlim(8.5, 15.5)
plt.tight_layout()
plt.savefig('Figure6a_Energy_Dynamics.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("   ✓ Figure6a_Energy_Dynamics.png")

# =========================================================
# FIGURE 6b: Flow Probability by Participant
# Colors: Participant 1 = Blue (#2E86AB), Participant 2 = Orange (#F18F01), Participant 3 = Red (#C73E1D)
# =========================================================
print("\nCreating Figure 6b: Flow Probability by Participant...")
print("   Participant 1 = Blue (#2E86AB)")
print("   Participant 2 = Orange (#F18F01)")
print("   Participant 3 = Red (#C73E1D)")

fig5, ax = plt.subplots(figsize=(12, 7))
fig5.suptitle('Figure 6b: Flow State Probability by Participant', fontsize=16, fontweight='bold')

for p in participants:
    sub = df_flow[df_flow['Participant'] == p]
    if len(sub) > 0:
        hourly_flow_p = sub.groupby('Hour')['Flow'].mean() * 100
        ax.plot(hourly_flow_p.index, hourly_flow_p.values, 'o-', 
                color=participant_colors[p], linewidth=2.5, markersize=9, label=f'{p} ({participant_colors[p]})')
        for h, val in hourly_flow_p.items():
            ax.text(h, val + 3, f'{val:.0f}%', ha='center', fontsize=9, fontweight='bold')

ax.axvline(x=13, color=COLORS['Dip line'], linestyle='--', linewidth=2.5, alpha=0.7, label='13:00 (Mid-day dip)')
ax.fill_between([12.5, 13.5], 0, 100, alpha=0.15, color=COLORS['Dip line'])
ax.set_xlabel('Hour of Day', fontsize=13)
ax.set_ylabel('Flow Probability (%)', fontsize=13)
ax.set_title('Flow State Probability by Participant', fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 105)
ax.set_xlim(8.5, 15.5)
plt.tight_layout()
plt.savefig('Figure6b_Flow_Probability_by_Participant.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("   ✓ Figure6b_Flow_Probability_by_Participant.png")

# =========================================================
# SUMMARY
# =========================================================
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

print("\n--- Figure 5: Hourly means (Attention, Energy, Motivation) ---")
print("-"*65)
print(f"{'Hour':<8} {'Attention':<12} {'Energy':<12} {'Motivation':<12}")
print("-"*65)
for h in sorted(df_daily['Hour'].unique()):
    subset = df_daily[df_daily['Hour'] == h]
    print(f"{h}:00     {subset['Attention'].mean():.0f}%         {subset['Energy'].mean():.0f}%         {subset['Motivation'].mean():.0f}%")

print("\n--- Figure 5b: Flow Probability by hour ---")
print("-"*50)
for h in sorted(df_flow['Hour'].unique()):
    subset = df_flow[df_flow['Hour'] == h]
    print(f"Hour {h}:00 → Flow: {subset['Flow'].mean()*100:.1f}% (n={len(subset)})")

print("\n--- Figure 4: Correlations with Flow State ---")
print("-"*45)
print(f"Energy Level vs Flow:     r = {df_corr['Energy'].corr(df_corr['Flow']):.3f}")
print(f"Motivation vs Flow:       r = {df_corr['Motivation'].corr(df_corr['Flow']):.3f}")
print(f"Attention/Focus vs Flow:  r = {df_corr['Attention'].corr(df_corr['Flow']):.3f}")

print("\n" + "="*60)
print("ALL FIGURES GENERATED SUCCESSFULLY")
print("="*60)
print("\nOutput files:")
print("   1. Figure4_Correlations.png")
print("   2. Figure5_Daily_Dynamics.png")
print("   3. Figure5b_Flow_Probability.png")
print("   4. Figure6a_Energy_Dynamics.png")
print("   5. Figure6b_Flow_Probability_by_Participant.png")