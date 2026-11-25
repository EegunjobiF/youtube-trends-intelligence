# YouTube Trends Collector

A single AWS Lambda that, every day at 10:00 AM (Lagos time), pulls the YouTube
Data API v3 "most popular" chart and writes it to S3 as JSON and CSV.
The CSV has the exact 16 columns of the historical `USvideos.csv`, so it appends with no cleaning.

```
EventBridge Scheduler (10:00 Africa/Lagos) -> Lambda (collector) -> S3
s3://youtube-trends-intelligence-data-feranmi/raw/youtube/trending/year=YYYY/month=MM/day=DD/trending_YYYY-MM-DDTHH-MM-SSZ.{json,csv}
```

## Repo layout

```
youtube-trends-collector/
├── src/lambda_function.py          # the only code that ships to Lambda (lambda_handler entrypoint)
├── notebooks/01_collector_dev.ipynb# local dev/test notebook; imports src/, no duplicated logic
├── tests/test_lambda_function.py   # offline unit tests (pytest)
├── iam/                            # IAM policies + scheduler target (JSON)
├── scripts/package.py              # builds build/collector.zip (cross-platform)
├── requirements.txt                # LOCAL dev dependencies only
├── .env.example  env.example.json  # copy to .env / env.json (both git-ignored)
├── .gitignore
└── README.md
```

## Why zip (not SAM)

The collector has one file and no third-party dependencies (`boto3` is built into the
Lambda runtime), so a zip + AWS CLI is the simplest deploy. Move to AWS SAM/Terraform
if you later add more functions or want the schedule and IAM defined as code.

## 1. Local setup (Anaconda)

```
conda create -n yt-collector python=3.12 -y
conda activate yt-collector
pip install -r requirements.txt
copy .env.example .env        (Windows)   |   cp .env.example .env   (Mac/Linux)
```
Edit `.env` and paste your real key (39 characters, starts with `AIza`). Never commit it.

## 2. Test locally

```
pytest                         # offline unit tests
jupyter notebook               # open notebooks/01_collector_dev.ipynb, Kernel > Restart & Run All
```
Cell 1 stops with a clear message if the key is empty, a placeholder, or the wrong length.
Cell 5 writes to `raw/youtube/_local_test/` using your local AWS credentials
(`aws configure`); Cell 7 deletes those test files.

## 3. IAM role for the Lambda

Replace `<ACCOUNT_ID>` (find it with `aws sts get-caller-identity`). Run from the repo root:

```
aws iam create-role --role-name youtube-collector-role --assume-role-policy-document file://iam/trust-policy.json
aws iam attach-role-policy --role-name youtube-collector-role --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam put-role-policy --role-name youtube-collector-role --policy-name s3-put-trending --policy-document file://iam/lambda-s3-put-policy.json
```
`iam/lambda-s3-put-policy.json` allows only `s3:PutObject` on `raw/youtube/trending/*`.
`AWSLambdaBasicExecutionRole` is the minimum that lets the function write CloudWatch logs;
without it you would have no logs to check.

## 4. Create the Lambda (deploy from local)

Use the same region as your bucket (`aws s3api get-bucket-location --bucket youtube-trends-intelligence-data-feranmi`).

```
copy env.example.json env.json     (then edit env.json and paste your real key)
python scripts/package.py
aws lambda create-function --function-name youtube-trending-collector --runtime python3.12 --handler lambda_function.lambda_handler --role arn:aws:iam::<ACCOUNT_ID>:role/youtube-collector-role --zip-file fileb://build/collector.zip --timeout 60 --memory-size 256 --environment file://env.json
```
(If the role was just created and you get "cannot be assumed", wait 10 seconds and retry.)

Optional variables: `REGION_CODE` (default `US`), `MAX_VIDEOS` (default `200`), `S3_PREFIX`.

Redeploy after code changes:
```
python scripts/package.py
aws lambda update-function-code --function-name youtube-trending-collector --zip-file fileb://build/collector.zip
```
Change env vars: edit `env.json`, then
`aws lambda update-function-configuration --function-name youtube-trending-collector --environment file://env.json`

## 5. Test it in AWS

```
aws lambda invoke --function-name youtube-trending-collector --cli-binary-format raw-in-base64-out --payload "{}" out.json
type out.json            (Mac/Linux: cat out.json)
```
Expect `{"statusCode": 200, "body": "{... \"records\": 200 ...}"}` and two new files under
`raw/youtube/trending/year=.../month=.../day=.../`.

## 6. Schedule: every day at 10:00 AM

| What you mean | Service | Expression | Timezone |
|---|---|---|---|
| **10:00 AM Lagos** (recommended) | EventBridge **Scheduler** | `cron(0 10 * * ? *)` | `Africa/Lagos` |
| 10:00 AM Lagos, legacy EventBridge rule (UTC only) | EventBridge rule | `cron(0 9 * * ? *)` | UTC |
| 10:00 AM UTC (= 11:00 AM Lagos) | EventBridge rule | `cron(0 10 * * ? *)` | UTC |

Lagos is UTC+1 all year (no daylight saving), so 09:00 UTC is always 10:00 Lagos.
Legacy rules always run in UTC; Scheduler lets you set the timezone directly.

Create the Scheduler role and schedule (replace `<ACCOUNT_ID>` and `<REGION>` in the two
`iam/scheduler-*.json` files first):

```
aws iam create-role --role-name youtube-collector-scheduler-role --assume-role-policy-document file://iam/scheduler-trust-policy.json
aws iam put-role-policy --role-name youtube-collector-scheduler-role --policy-name invoke-collector --policy-document file://iam/scheduler-invoke-policy.json
aws scheduler create-schedule --name youtube-trending-daily-10am --schedule-expression "cron(0 10 * * ? *)" --schedule-expression-timezone "Africa/Lagos" --flexible-time-window Mode=OFF --target file://iam/scheduler-target.json
```
The target allows 2 retries within 1 hour, so a failed run does not retry for a day.

## 7. CloudWatch logs

```
aws logs tail /aws/lambda/youtube-trending-collector --since 1h
aws logs tail /aws/lambda/youtube-trending-collector --follow
```
Or Console > CloudWatch > Log groups > `/aws/lambda/youtube-trending-collector`.
A healthy run logs `Fetched 200 trending videos`, two `Wrote s3://...` lines and `Run complete`.
Failures log the HTTP status and Google's message (the API key is never logged).

## 8. Stop / pause / resume

Pause (keeps the schedule, can resume):
```
aws scheduler update-schedule --name youtube-trending-daily-10am --schedule-expression "cron(0 10 * * ? *)" --schedule-expression-timezone "Africa/Lagos" --flexible-time-window Mode=OFF --target file://iam/scheduler-target.json --state DISABLED
```
Resume: same command with `--state ENABLED`.
Stop permanently: `aws scheduler delete-schedule --name youtube-trending-daily-10am`
Optional cleanup: `aws lambda delete-function --function-name youtube-trending-collector`

## Data notes

- `trending_date` is the run date in UTC (`YYYY-MM-DD`), never the publish date.
- `publish_time` is normalised to the historical format `2017-11-13T17:13:01.000Z`.
- `tags` joined with `|`, empty string when none. Thumbnail is always `default.url`.
- `dislikes` is always 0: YouTube removed public dislike counts in December 2021.
- `comments_disabled` is True when `commentCount` is missing; `ratings_disabled` is True when
  `likeCount` is missing. Booleans are written `True`/`False`, like USvideos.csv (pandas reads either case).
- Each run writes a new timestamped file. Manual test invokes on the same day create extra files,
  so de-duplicate on (`video_id`, `trending_date`) before appending to history.
- Quota: one run is about 4 API calls (1 unit each) against the default 10,000 units/day.
