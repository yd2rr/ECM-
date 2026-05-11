import openpyxl
import sys
sys.stdout.reconfigure(encoding='utf-8')

wb = openpyxl.load_workbook('知识库模板.xlsx')

for name in wb.sheetnames:
    if name == '填写说明':
        continue
    ws = wb[name]
    # Find the column index for "填写者"
    header = [cell.value for cell in ws[1]]
    try:
        filler_col = header.index('填写者')
    except ValueError:
        print(f'Sheet "{name}": No "填写者" column found, skipping')
        continue

    empty_rows = []
    filled_rows = []
    for row_idx in range(2, ws.max_row + 1):
        filler_val = ws.cell(row=row_idx, column=filler_col + 1).value
        if filler_val is None or str(filler_val).strip() == '':
            empty_rows.append(row_idx)
        else:
            filled_rows.append(row_idx)

    print(f'\nSheet "{name}":')
    print(f'  Total data rows: {ws.max_row - 1}')
    print(f'  Filled: {len(filled_rows)}')
    print(f'  Empty (need fill): {len(empty_rows)}')
    if empty_rows:
        # Show first few empty rows with their data
        print(f'  Empty row numbers: {empty_rows[:20]}{"..." if len(empty_rows) > 20 else ""}')
        # Show a sample of what an empty row looks like
        if empty_rows:
            sample_row = empty_rows[0]
            row_data = [ws.cell(row=sample_row, column=c).value for c in range(1, ws.max_column + 1)]
            print(f'  Sample empty row {sample_row}: {row_data}')

print('\n' + '='*60)
print('TOTAL SUMMARY')
total = 0
for name in wb.sheetnames:
    if name == '填写说明':
        continue
    ws = wb[name]
    header = [cell.value for cell in ws[1]]
    try:
        filler_col = header.index('填写者')
    except ValueError:
        continue
    count = sum(1 for row_idx in range(2, ws.max_row + 1)
                if ws.cell(row=row_idx, column=filler_col + 1).value is None
                or str(ws.cell(row=row_idx, column=filler_col + 1).value).strip() == '')
    total += count
    print(f'  {name}: {count}')
print(f'  TOTAL EMPTY: {total}')
