"""Evidence-based system report generation without fabricated metrics."""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path


def generate_system_report(out_dir: str | Path, evidence: dict | None = None) -> dict:
    """Write JSON, CSV summary, and HTML report from supplied verified evidence."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        'project': (
            'AI-Driven Facial Biometric Security Framework for Authentication, '
            'Deepfake Detection, and Anti-Spoofing'
        ),
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'evidence': evidence or {},
        'measured_metrics': evidence or {},
        'limitations': [
            'No PAD/deepfake checkpoints are assumed available.',
            'Risk score is a preliminary heuristic, not calibrated probability.',
            'Live biometric performance must be reported only from executed experiments.',
        ],
    }
    json_path = out / 'system_report.json'
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')

    csv_path = out / 'system_report.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['section', 'key', 'value'])
        for section, values in (evidence or {}).items():
            if isinstance(values, dict):
                for key, value in values.items():
                    writer.writerow([section, key, json.dumps(value, sort_keys=True)])
            else:
                writer.writerow([section, '', json.dumps(values, sort_keys=True)])

    rows = ''.join(
        f'<tr><td>{html.escape(str(section))}</td><td><pre>{html.escape(json.dumps(values, indent=2))}</pre></td></tr>'
        for section, values in (evidence or {}).items()
    )
    html_path = out / 'system_report.html'
    html_path.write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>FYP Security Report</title>'
        '<style>body{font-family:system-ui;margin:2rem}table{border-collapse:collapse;width:100%}'
        'td,th{border:1px solid #bbb;padding:.5rem;text-align:left}pre{white-space:pre-wrap}</style>'
        '</head><body><h1>AI-Driven Facial Biometric Security Framework for '
        'Authentication, Deepfake Detection, and Anti-Spoofing</h1>'
        f'<p>Generated: {html.escape(report["generated_at"])}</p>'
        '<table><thead><tr><th>Section</th><th>Evidence</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
        '<h2>Known limitations</h2><ul>' + ''.join(
            f'<li>{html.escape(item)}</li>' for item in report['limitations']
        ) + '</ul></body></html>',
        encoding='utf-8',
    )
    return {'json': str(json_path), 'csv': str(csv_path), 'html': str(html_path)}
