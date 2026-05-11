import openpyxl
import sys
sys.stdout.reconfigure(encoding='utf-8')

wb = openpyxl.load_workbook('知识库模板.xlsx')
print('Sheets:', wb.sheetnames)

for name in wb.sheetnames:
    ws = wb[name]
    print(f'\n{"="*60}')
    print(f'Sheet: {name}')
    print(f'Rows: {ws.max_row}, Cols: {ws.max_column}')
    print(f'{"="*60}')

    for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=min(ws.max_row, 150), values_only=True), 1):
        values = list(row)
        # Only print non-empty rows
        if any(v is not None for v in values):
            print(f'Row {row_idx}: {values}')
