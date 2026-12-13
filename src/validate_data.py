import sys
import pandas as pd
import great_expectations as gx
from great_expectations import expectations as gxe

DATA = "data/processed/train_processed.csv"

COLUMNS = [
    "Store", "Dept", "Date", "Weekly_Sales", "IsHoliday", "Type", "Size",
    "Temperature", "Fuel_Price", "MarkDown1", "MarkDown2", "MarkDown3",
    "MarkDown4", "MarkDown5", "CPI", "Unemployment", "Year", "Month",
    "Week", "Lag_52",
]


def build_suite():
    suite = gx.ExpectationSuite(name="walmart_suite")

    # Estructura
    suite.add_expectation(gxe.ExpectTableColumnsToMatchSet(column_set=COLUMNS))
    suite.add_expectation(gxe.ExpectTableRowCountToBeBetween(min_value=400000))
    suite.add_expectation(gxe.ExpectCompoundColumnsToBeUnique(column_list=["Store", "Dept", "Date"]))

    # Sin nulos en columnas clave
    for col in ["Store", "Dept", "Date", "Weekly_Sales", "Type", "Size",
                "Temperature", "Fuel_Price", "CPI", "Unemployment"]:
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=col))

    # Rangos y valores lógicos
    suite.add_expectation(gxe.ExpectColumnUniqueValueCountToBeBetween(column="Store", min_value=45, max_value=45))
    suite.add_expectation(gxe.ExpectColumnValuesToBeInSet(column="Type", value_set=[0, 1, 2]))
    suite.add_expectation(gxe.ExpectColumnValuesToBeInSet(column="IsHoliday", value_set=[0, 1]))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="Size", min_value=1))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="CPI", min_value=100, max_value=300))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="Unemployment", min_value=0, max_value=30))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="Fuel_Price", min_value=0, max_value=10))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="Temperature", min_value=-30, max_value=130))

    # Ventas: se toleran algunas negativas (devoluciones), pero como máximo el 1 %
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="Weekly_Sales", min_value=0, mostly=0.99))
    return suite


def main():
    df = pd.read_csv(DATA, parse_dates=["Date"])

    context = gx.get_context(mode="ephemeral")
    source = context.data_sources.add_pandas("walmart")
    asset = source.add_dataframe_asset(name="train_processed")
    batch_def = asset.add_batch_definition_whole_dataframe("full")
    batch = batch_def.get_batch(batch_parameters={"dataframe": df})

    suite = context.suites.add(build_suite())
    results = batch.validate(suite)

    for r in results.results:
        estado = "OK   " if r.success else "FALLA"
        col = r.expectation_config.kwargs.get("column", "")
        print(f"{estado} {r.expectation_config.type} {col}")

    if not results.success:
        print("\nValidación fallida: el pipeline se detiene.")
        sys.exit(1)
    print("\nValidación superada: los datos están listos para entrenar.")


if __name__ == "__main__":
    main()