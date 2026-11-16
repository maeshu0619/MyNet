"""Export real route/gradient/codec verification records, without synthetic RD data."""
import argparse
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    run=args.root/'conditional_verified'
    gradients=rows(run/'gradients.jsonl')
    training=rows(run/'checkpoints/compression_conditions.jsonl')
    validation=json.loads((run/'fixed_validation.json').read_text())
    bd=args.root/'conditional_bd_verified'
    status=json.loads((bd/'run_status.json').read_text())
    measurements=rows(bd/'rd_points.jsonl')
    summary=json.loads((bd/'summary.json').read_text())
    parity=json.loads((args.root/'final_main_route_parity.json').read_text())
    result=dict(main_parity=parity,training=training,gradients=gradients,
                fixed_validation=validation,bd_status=status,bd_summary=summary['summary'])
    (args.output/'verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    from openpyxl import Workbook
    workbook=Workbook();workbook.remove(workbook.active)
    def sheet(name, records):
        ws=workbook.create_sheet(name)
        columns=list(dict.fromkeys(k for r in records for k in r))
        ws.append(columns)
        for record in records:
            ws.append([json.dumps(record[k],ensure_ascii=False) if isinstance(record.get(k),(list,dict))
                       else record.get(k) for k in columns])
        ws.freeze_panes='A2'
        ws.auto_filter.ref=ws.dimensions
    sheet('Main route parity',[parity])
    sheet('Actual training conditions',training)
    sheet('Fixed validation',validation['conditions'])
    flattened=[]
    for record in gradients:
        for name,values in record['modules'].items():
            row=dict(step=record['step'],module=name,**values)
            for source, groups in record['actual_sources'].items():
                for metric,value in groups.get(name,{}).items():
                    row[source+'_'+metric]=value
            flattened.append(row)
    sheet('Gradients and updates',flattened)
    sheet('Actual RD points',measurements)
    sheet('BD rate',summary['summary'])
    sheet('BD completion',[status])
    workbook.save(args.output/'verification.xlsx')
    print(json.dumps(dict(output=str(args.output),status=status['status'],rd_points=len(measurements))))


if __name__=='__main__':
    main()
