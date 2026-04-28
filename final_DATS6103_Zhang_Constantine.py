#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, pointbiserialr
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
import statsmodels.api as sm
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
#%%
df = pd.read_csv('communitycollege.csv')
#%%
print(df.head())
print(df.info())
print(df.shape)
# %%
## EDA

#1. Distrubution of the outcome variable: educ86 and main iintersest variable: twoyr. 
print(f'Summary statistic for outcome variable educ86',df['educ86'].describe())
print(f'Proportion of two outcomes in variable twoyr',df['twoyr'].value_counts())

# %%
#2. Visualization of two main variables

plt.hist(df['educ86'], bins=30, color='skyblue', edgecolor='black')
plt.xlabel('years of education')
plt.ylabel('population number')
plt.title('Distribution of Years of education completed by 1986')
plt.show()

counts = df['twoyr'].value_counts()
plt.bar( counts.index, counts.values, color='red')
plt.ylabel('population number')
plt.title('Distribution of whether or not the person started at a two-year college')
plt.xticks(counts.index, ["Four year / No college","Two year college"])
plt.show()

# %%
#3. Confounding variable correlation test 

binary_vars = ['female', 'black', 'hispanic', 'dadvoc', 'dadsome', 'dadcoll',
               'momvoc', 'momsome', 'momcoll', 'ownhome', 'urban']
continuous_vars = ['bytest', 'fincome', 'perwhite']

confounders = binary_vars + continuous_vars

def correlation_test(df, confounder, var_type):
    if var_type == 'binary':
        # Point-biserial for binary vs continuous
        corr_educ, pval_educ = pointbiserialr(df[confounder], df['educ86'])
        # Phi coefficient for binary vs binary
        corr_twoyr, pval_twoyr = pearsonr(df[confounder], df['twoyr'])
    else:
        # Pearson for continuous vs continuous
        corr_educ, pval_educ = pearsonr(df[confounder], df['educ86'])
        corr_twoyr, pval_twoyr = pearsonr(df[confounder], df['twoyr'])
    return corr_educ, pval_educ, corr_twoyr, pval_twoyr

results = []

for confounder in confounders:
    var_type = 'binary' if confounder in binary_vars else 'continuous'
    corr_educ, pval_educ, corr_twoyr, pval_twoyr = correlation_test(df, confounder, var_type)
    
    if var_type == 'binary':
        test_vs_educ = 'Point-Biserial'
        test_vs_twoyr = 'Phi Coefficient'
    else:
        test_vs_educ = 'Pearson'
        test_vs_twoyr = 'Pearson'
    
    results.append({
        'variable': confounder,
        'type': var_type,
        'test_vs_educ86': test_vs_educ,
        'corr_educ86': round(corr_educ, 4),
        'pval_educ86': pval_educ,
        'test_vs_twoyr': test_vs_twoyr,
        'corr_twoyr': round(corr_twoyr, 4),
        'pval_twoyr': pval_twoyr,
    })

Corr_results_df = pd.DataFrame(results)

# Filter confounders significant at 5% level 
Corr_results_df['true_confounder'] = (
    (Corr_results_df['pval_educ86'] < 0.05) &
    (Corr_results_df['pval_twoyr'] < 0.05)
)

significant_confounders = Corr_results_df[Corr_results_df['true_confounder']]['variable'].tolist()
print(f"Significant confounders: {significant_confounders}")
print(Corr_results_df[Corr_results_df['true_confounder']][[
    'variable', 'type', 'test_vs_educ86', 'corr_educ86', 'pval_educ86',
    'test_vs_twoyr', 'corr_twoyr', 'pval_twoyr', 'true_confounder'
]].to_string(index=False))
# %% 
# Visualization Love Plot

plt.figure(figsize=(8, 6))
plt.scatter( Corr_results_df['corr_educ86'],Corr_results_df['variable'], label='educ86', color='blue')
plt.scatter( Corr_results_df['corr_twoyr'],Corr_results_df['variable'], label='twoyr', color='red')
plt.axvline(x=0, color='black', linestyle='--')
plt.title('Correlation of significant counfounding variables against outcome variable and main right hand side variable')
plt.legend()
plt.show()

# %%
# 4. Difference in Distribution of treatment and control group in counfounding variables

continuous = []
binary = []

for confounder in significant_confounders:
    if df[confounder].nunique() <= 2:
        binary.append(confounder)
    else:
        continuous.append(confounder)

print('continuous variables ', continuous)
print('binary variables', binary)

def plot_continuous(df,y):
    df[df['twoyr'] == 0][y].plot(kind='kde', label='Control (four year or no college)')
    df[df['twoyr'] == 1][y].plot(kind='kde', label='Treatment (two year)')
    plt.title(f'Distribution of {y} by College Type')
    plt.xlabel(y)
    plt.legend()
    plt.show()

def plot_binary(df, y):
    ax = df.groupby('twoyr')[y].mean().plot(kind='bar')
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.3f}', 
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha='center', va='bottom')
    plt.title(f'Distribution of {y} by College Type')
    plt.ylabel("Proportion")
    plt.xticks([0, 1], ['Control (four year or no college)', 'Treatment (two year)'], rotation=0)
    plt.show()


for counfounder in continuous: 
    plot_continuous(df,counfounder)

for counfounder in binary: 
    plot_binary(df,counfounder)

plot_continuous(df,'educ86')
# %%
# Summary table of mean between counfounding variables between treatment and control group
df.groupby('twoyr')[confounders + ['educ86']].mean().T
# %%

#5. Causal Inference

"""Three methods: OLS with control,Instrument Variable,Causal Forest """

# %%
# OLS with control
controls = ' + '.join(significant_confounders)
model_OLS = smf.ols(f'educ86 ~ twoyr + {controls}', data=df).fit()
print(model_OLS.summary())
# %%
first_stage = smf.ols('twoyr ~ dist2yr + dist4yr + ' + ' + '.join(significant_confounders), data=df).fit()
print(first_stage.summary())
# %%
# Instrument Variable

dependent = df['educ86']
endogenous = df[['twoyr']]
instruments = df[['dist2yr', 'dist4yr']]
exogenous = sm.add_constant(df[significant_confounders])

iv_model = IV2SLS(dependent, exogenous, endogenous, instruments).fit()
print(iv_model.summary)

# %%
# Causal Forest

# Extracting data 

Y = df['educ86'].values          
T = df['twoyr'].values           
X = df[confounders].values        
W = None                         

# First Stage, fit y and treatment variable

cf = CausalForestDML(
    model_y=RandomForestRegressor(),
    model_t=RandomForestRegressor(),
    n_estimators=200,
    random_state=42
)

cf.fit(Y, T, X=X)

# Avg Treatment Effect

ate = cf.ate(X)
print(f'Average Treatment Effect: {ate:.3f}')

ite = cf.effect(X)

ate_interval = cf.ate_interval(X, alpha=0.05)
print(f'ATE: {ate:.3f}')
print(f'95% CI: ({ate_interval[0]:.3f}, {ate_interval[1]:.3f})')

# Plot of leaf coefficient, treatment effect

ite = cf.effect(X)
plt.hist(ite, bins=30, color='skyblue', edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--')
plt.title('Distribution of Individual Treatment Effects')
plt.xlabel('Treatment Effect')
plt.ylabel('Count')
plt.show()

# Feature Importance

importances = cf.feature_importances_
importance_df = pd.DataFrame({
    'variable': confounders,
    'importance': importances
}).sort_values('importance', ascending=False)

print(importance_df)
# %%
importance_df.plot(kind='barh', x='variable', y='importance', 
                   legend=False, color='skyblue')
plt.title('Feature Importance in Causal Forest')
plt.xlabel('Importance')
plt.axvline(x=0, color='black')
plt.tight_layout()
plt.show()
# %%
plt.scatter(df['bytest'], ite, alpha=0.3, color='skyblue')
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Treatment Effect by Test Score')
plt.xlabel('Test Score (bytest)')
plt.ylabel('Individual Treatment Effect')
plt.show()

plt.scatter(df['fincome'], ite, alpha=0.3, color='skyblue')
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Treatment Effect by Family Income')
plt.xlabel('Family Income')
plt.ylabel('Individual Treatment Effect')
plt.show()

ate_bounds = cf.ate_interval(X=X, alpha=0.05)
ate_lb, ate_ub = ate_bounds[0], ate_bounds[1]
ate = cf.ate(X=X)

print(f"ATE: {ate:.4f}")
print(f"95% CI: ({ate_lb:.4f}, {ate_ub:.4f})")
# %%
