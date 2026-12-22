"""Formatted Excel export."""
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


def export_excel(all_df, file_name):
    all_df.to_excel(file_name, index=False, sheet_name="Results")

    wb = load_workbook(file_name)
    ws = wb["Results"]

    # Couleurs
    header_color = "1F4E78"
    white = "FFFFFF"

    # Mise en forme de l'en-tête
    for cell in ws[1]:
        cell.fill = PatternFill(
            start_color=header_color,
            end_color=header_color,
            fill_type="solid"
        )
        cell.font = Font(
            bold=True,
            color=white,
            size=11
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    # Hauteur de l'en-tête
    ws.row_dimensions[1].height = 30

    # Création d'un tableau Excel avec lignes alternées
    if ws.max_row >= 2 and ws.max_column >= 1:
        tab = Table(
            displayName="ResultsTable",
            ref=ws.dimensions
        )

        style = TableStyleInfo(
            name="TableStyleMedium2",
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=False,
            showColumnStripes=False
        )

        tab.tableStyleInfo = style
        ws.add_table(tab)

    # Ajustement automatique des colonnes
    for column in ws.columns:
        max_length = 0
        column_letter = get_column_letter(column[0].column)

        for cell in column:
            if cell.value is not None:
                max_length = max(max_length, len(str(cell.value)))

        ws.column_dimensions[column_letter].width = min(max_length + 4, 45)

    # Alignement vertical
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="center")

    # Figer la première ligne
    ws.freeze_panes = "A2"

    # Activer les filtres
    ws.auto_filter.ref = ws.dimensions

    # Sauvegarde
    wb.save(file_name)

    print(f"Fichier Excel créé avec succès : {file_name}")
