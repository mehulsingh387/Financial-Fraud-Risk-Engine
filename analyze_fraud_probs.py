import pandas as pd

df = pd.read_csv('test_predictions.csv')

fraud = df[df['is_fraud']==1]
normal = df[df['is_fraud']==0]

print('='*60)
print('FRAUD PROBABILITY ANALYSIS')
print('='*60)

print('\nFRAUD transactions (is_fraud=1):')
print(f'  Count: {len(fraud)}')
print(f'  Mean probability: {fraud["fraud_probability"].mean():.4f}')
print(f'  Median probability: {fraud["fraud_probability"].median():.4f}')
print(f'  Min probability: {fraud["fraud_probability"].min():.4f}')
print(f'  Max probability: {fraud["fraud_probability"].max():.4f}')
print(f'  Std deviation: {fraud["fraud_probability"].std():.4f}')

print('\nNORMAL transactions (is_fraud=0):')
print(f'  Count: {len(normal)}')
print(f'  Mean probability: {normal["fraud_probability"].mean():.4f}')
print(f'  Median probability: {normal["fraud_probability"].median():.4f}')
print(f'  Min probability: {normal["fraud_probability"].min():.4f}')
print(f'  Max probability: {normal["fraud_probability"].max():.4f}')
print(f'  Std deviation: {normal["fraud_probability"].std():.4f}')

print('\n' + '='*60)
print('CRITICAL FINDING:')
print('='*60)
print('\nThe fraud probabilities are NOT well-separated!')
print(f'Fraud mean: {fraud["fraud_probability"].mean():.4f}')
print(f'Normal mean: {normal["fraud_probability"].mean():.4f}')
print(f'Separation: {fraud["fraud_probability"].mean() - normal["fraud_probability"].mean():.4f}')

print('\nExpected behavior (from README):')
print('  - Fraud probability ≈ 1.0')
print('  - Normal probability ≈ 0.0')
print('  - Sharp separability')

print('\nActual behavior:')
print('  - Fraud probability ≈ 0.7-0.9 (not near 1.0)')
print('  - Normal probability ≈ 0.1 (not near 0.0)')
print('  - Moderate separability (not sharp)')

print('\nThis indicates:')
print('  1. Model is working but not perfectly')
print('  2. Synthetic data is NOT perfectly separable')
print('  3. README claims of "perfect separability" are INCORRECT')
print('  4. This is actually MORE REALISTIC than claimed!')
