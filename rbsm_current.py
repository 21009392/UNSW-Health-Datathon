"""Reconstruct current equal-weight RBSM from supplied pre-scored indicators."""
from pathlib import Path
import argparse
import pandas as pd


def score_groups(data, keys, expected):
    out = data.groupby(keys, dropna=False).agg(
        risk_points=('Risk_Rating', lambda x: x.sum(min_count=1)),
        reported_indicators=('Risk_Indicator', 'size'),
        valid_indicators=('Risk_Rating', 'count'),
    ).reset_index()
    out['expected_indicators'] = out['Domain'].map(expected) if 'Domain' in keys else sum(expected.values())
    out['missing_ratings'] = out.reported_indicators - out.valid_indicators
    out['absent_indicators'] = out.expected_indicators - out.reported_indicators
    out['maximum_possible_points'] = 5 * out.valid_indicators
    out['risk_percentage'] = 100 * out.risk_points / out.maximum_possible_points.replace(0, float('nan'))
    out['coverage_percentage'] = 100 * out.valid_indicators / out.expected_indicators
    out['complete'] = out.valid_indicators.eq(out.expected_indicators)
    return out


def main(input_path, output_dir):
    data = pd.read_csv(input_path)
    data = data.loc[data.Cost_Center_Level.eq('Facility')].copy()
    data['Date_Key'] = pd.to_datetime(data.Date_Key, dayfirst=True, errors='raise')
    data['Risk_Rating'] = pd.to_numeric(data.Risk_Rating, errors='raise')
    if (~data.Risk_Rating.dropna().isin(range(6))).any():
        raise ValueError('Risk ratings must be integers from 0 to 5.')
    keys = ['Date_Key', 'Facility_Number']
    if data.duplicated(keys + ['Domain', 'Risk_Indicator']).any():
        raise ValueError('Duplicate facility/date/indicator records.')
    expected = data.groupby('Domain').Risk_Indicator.nunique().to_dict()
    overall = score_groups(data, keys, expected)
    domain = score_groups(data, keys + ['Domain'], expected)
    names = data[keys + ['Facility_Name']].drop_duplicates()
    overall = overall.merge(names, on=keys, validate='one_to_one')
    domain = domain.merge(names, on=keys, validate='many_to_one')
    overall['risk_rank'] = overall.groupby('Date_Key').risk_percentage.rank(ascending=False, method='min')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(output_dir / 'facility_risk.csv', index=False)
    domain.to_csv(output_dir / 'domain_risk.csv', index=False)
    print(f'{len(overall)} facility-month scores; {len(domain)} domain-month scores')
    print(f'Complete facility-month scores: {overall.complete.sum()}')
    print(overall.sort_values(['Date_Key','risk_rank'], ascending=[False,True]).head(10).to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='data/UNSW_RBSM_Data.csv')
    parser.add_argument('--output', default='current_rbsm_results')
    args = parser.parse_args()
    main(args.input, args.output)
