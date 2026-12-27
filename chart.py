"""Regenerate the README figure from the aggregate metrics."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).parent
scores = pd.read_csv(root / 'scores.csv')
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['svg.hashsalt'] = 'churn'
fig, ax = plt.subplots(figsize=(9, 3.25))
fig.subplots_adjust(left=.235, right=.92, top=.70, bottom=.18)
fig.text(.035, .84, 'Who cancelled among the 20% selected?', fontsize=18,
         color='#132c46', weight='bold')
fig.text(.035, .73, 'Mean precision across five folds     /     Dots show individual folds',
         fontsize=11, color='#445d74')
for i, model in enumerate(['Base rate', 'Tree', 'Logistic']):
    values = scores.loc[scores.model == model, 'precision']
    colour = ['#a5b4c1', '#6d98c6', '#0e8876'][i]
    ax.barh(i, values.mean(), height=.57, color=colour)
    ax.scatter(values, [i] * 5, c='#152c45', edgecolor='white', s=44, zorder=4)
    ax.text(1.02, i, f'{values.mean():.1%}', va='center', weight='bold', color='#152c45')
ax.set_yticks(range(3), ['Random selection', 'Decision tree', 'Logistic regression'])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.set_axisbelow(True)
ax.grid(axis='x', color='#dfe7ed')
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=9, colors='#233e53')
fig.savefig(root / 'precision.svg', metadata={'Date': None})
