import json
import sys

import great_expectations as gx
import pandas as pd

# Load the training data
df = pd.read_csv("data/processed/train.csv")

# Tell GX which table to check
context = gx.get_context(mode="ephemeral")  # temporary workspace
source = context.data_sources.add_pandas("pandas_datasource")
asset = source.add_dataframe_asset(name="ratings_asset")
batch = asset.add_batch_definition_whole_dataframe("batch_def")

# The rules ("expectations")
e = gx.expectations
suite = context.suites.add(gx.ExpectationSuite(name="ratings_suite"))
for col in ["user_id", "movie_id", "rating", "timestamp"]:
    suite.add_expectation(e.ExpectColumnValuesToNotBeNull(column=col))  # no empty values
suite.add_expectation(e.ExpectColumnValuesToBeBetween(column="rating", min_value=1, max_value=5))
suite.add_expectation(e.ExpectColumnValuesToBeBetween(column="rating_normalized", min_value=0, max_value=1))
suite.add_expectation(e.ExpectTableRowCountToBeBetween(min_value=1000, max_value=2000000))

# Run the checks
validation = context.validation_definitions.add(
    gx.ValidationDefinition(name="ratings_validation", data=batch, suite=suite))
results = validation.run(batch_parameters={"dataframe": df}).results

# Save a report
passed = sum(r.success for r in results)
report = {
    "total_expectations": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "success_rate": passed / len(results),
    "details": [{"expectation": r.expectation_config.type,
                 "column": r.expectation_config.kwargs.get("column", "table"),
                 "success": r.success} for r in results],
}
with open("data/processed/validation_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(f"{passed}/{len(results)} rules passed")

# Quality gate: stop the pipeline below 80%
if report["success_rate"] < 0.8:
    sys.exit(1)