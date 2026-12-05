# AWS Setup

**Team infrastructure.** The team ran GPU jobs on EC2 and kept data and run outputs in a
private S3 bucket (`s3://cs-230-data`). You don't need any of this to use the repo: every
input can be rebuilt from public sources, as described in
[Reproducing from public sources](../README.md#reproducing-from-public-sources-no-aws-needed)
in the root README. These notes are kept because the job scripts (`run_*.sh`) assume this
setup, and they work for anyone with their own AWS account and bucket. Account-specific
values are shown as placeholders: `<ACCOUNT_ID>`, `<IAM_USER>`.

The setup follows the course's AWS guide, with a few changes for ease of use.

## Account Organization
The project has its own AWS account. Its root user created one IAM user that the team
shares, with most but not all of the root user's permissions. That IAM user's credentials
are used to sign into the console and to authenticate AWS commands run from a terminal.

## Logging into the AWS Console
Sign in as the IAM user (`arn:aws:iam::<ACCOUNT_ID>:user/<IAM_USER>`):

```
Account ID: <ACCOUNT_ID>
IAM username: <IAM_USER>
Password: from the team's account administrator
```
<img src="../docs-assets/aws-login.png" alt="IAM user sign-in page" width="200">

From here you can use the search bar to find services like S3 and EC2.

## Local CLI Access: (For commands outside of EC2)

Say you are on your laptop and want to run an AWS command. You need to authenticate yourself with the IAM role.

1. (One-Time)  If you haven't already, create a new profile for this account
```
aws configure --profile cs230
```
- You'll be prompted to input the credentials (user / password)

2. Verify the above command worked with the following:
```
aws sts get-caller-identity --profile cs230
```
Expected output:
```
{
    "UserId": "<IAM_USER_ID>",
    "Account": "<ACCOUNT_ID>",
    "Arn": "arn:aws:iam::<ACCOUNT_ID>:user/<IAM_USER>"
}
```

Now, on future AWS commands you can use the flag `--profile cs230` to specify the command is associated with this AWS profile:
```bash
# ex: copying data to S3 with the cs230 account:
aws s3 cp data/processed/variables.csv s3://cs-230-data/processed/ --profile cs230
```

Note: we don't need this authentication setup when running commands from EC2, if the instance is configured properly.

## Setting up a new EC2 Instance

Region: **US West (Oregon) / us-west-2** — our GPU quota request and account setup are scoped there.

1. Log into the AWS Console as the IAM user and switch the region selector (top right) to **US West (Oregon)**.
2. EC2 → **Launch instance**.
   - AMI: Amazon Linux 2023 for quick tests, or the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) for real GPU training.
    <img src="../docs-assets/ami-selection.png" alt="AWS console screenshot" width="800">
   - Instance type: `t3.micro` for testing, `g4dn.xlarge` for real training (needs the GPU quota increase approved first — see Ed's AWS guide, Section 1).

   - Key pair: the team's existing RSA key pair (`.pem`), or create one.

   - Security group: inbound SSH (port 22) from your own IP address only ("My IP"), as the
     course guide recommends. Update the source if your IP changes.

   - Under **Advanced details → IAM instance profile**, select the instance profile that grants S3 access to the team bucket (ours is named `ec2-s3-access`). Don't skip this — without it, any `aws s3` command on the instance fails with `Unable to locate credentials`.
   <img src="../docs-assets/iam-instance-profile.png" alt="AWS console screenshot" width="800">

3. Wait until the state is "Running" and status checks pass, then connect
<img src="../docs-assets/connect-instance.png" alt="AWS console screenshot" width="800">

4. Run the one-time environment setup:
   ```bash
   # env setup
   sudo apt-get update # ubuntu
   sudo apt-get install -y git tmux python3.12 python3.12-venv # ubuntu
   # linux: sudo dnf install -y git tmux python3.12
   # install repo - requires git login
   git clone https://github.com/Abhi-Gan/CS-230-Project-Code.git
   # setup virtual environment
   cd CS-230-Project-Code
   python3.12 -m venv .venv && source .venv/bin/activate
   # install python dependencies
   pip install --upgrade pip
   pip install -r requirements.txt
   # on a GPU instance (g4dn.xlarge) only -- adds CUDA/cuDNN (several GB)
   pip install -r requirements-gpu.txt
   ```
   - If the repo is private, `git clone` prompts for a username + password — use a GitHub [fine-grained personal access token](https://github.com/settings/personal-access-tokens) (Contents: Read-only, scoped to just this repo) as the password, not your actual GitHub password.
   - `requirements.txt` pins `geopandas==1.2.0`, which needs Python ≥3.11 — that's why we use `python3.12` above instead of the system default `python3`.
   - Skip `requirements-gpu.txt` on a `t3.micro` or anything without an NVIDIA GPU — there's no pip marker for "has a GPU", so this can't be automatic, and installing it anyway just wastes bandwidth and disk space (this is also what causes `/tmp` to fill up and large downloads to fail partway through, since `/tmp` is a small RAM-backed filesystem; if you need more working space on a GPU instance, set `export TMPDIR=~/tmp` after `mkdir -p ~/tmp` first).

5. Pull the dataset from S3 (see [`data/README.md`](../data/README.md#download-from-s3)).

We looked at EC2 Launch Templates to bake the AMI/instance type/key pair/security group/IAM role into a reusable preset, but decided the manual steps above are simple enough for now, given the team's size and timeline — not worth the extra moving part.

## Running a Job on an EC2 Instance
Via the console, connect to an existing EC2 instance. Make sure to select an instance that meets the hardware requirements of your job. Assume the setup in step 4 of the previous section has already been completed.

1. If necessary, download any new changes to the code and dependencies:
   ```bash
   cd CS-230-Project-Code
   git pull origin main
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   # on a GPU instance (g4dn.xlarge) only -- adds CUDA/cuDNN (several GB)
   pip install -r requirements-gpu.txt
   ```

2. Run the job inside `tmux` so it survives a dropped connection, chaining a
   shutdown onto the end with `;` (not `&&`) so the instance stops itself
   regardless of success or failure. To run the [proof-of-concept pipeline](../README.md#for-team-members-aws) (`src/poc/`, a toy end-to-end test of EC2 and S3):
   ```bash
   tmux new -s poc
   src/poc/run_poc.sh ; sudo shutdown -h now
   ```
   `run_poc.sh` downloads data, trains, and uploads results to S3 in
   sequence, always uploading before the shutdown runs — even on a crash, so
   the error log isn't lost.

   Optional reading:
   > `tmux` matters here even if you never check back in: without it, your SSH
   connection dropping mid-job (wifi hiccup, laptop sleeps) kills the job
   *and* the shutdown that was supposed to follow it, leaving the instance
   running and billing with nobody watching. Detach with `Ctrl-b` then `d`
   and close your laptop — the job (and the shutdown after it) keeps running
   either way. Only if you want to check progress: reattach with
   `tmux attach -t poc`.
   > The same `<job> ; sudo shutdown -h now` pattern applies for real training:
   see [Running Training](../src/modeling/README.md#running-training-ec2) in
   `src/modeling/` for `run_training.sh`, which trains the baselines and the
   MLP and uploads `data/runs/` to S3 the same way.

3. Confirm it actually stopped — the EC2 console should show "stopped" a
   minute or two after the job ends. Stopping halts compute billing; the EBS
   volume keeps billing a small amount until you `Terminate`. Stick with the
   stop default while you're still iterating on an instance (it preserves the
   repo clone, venv, and dependencies, so the next run doesn't redo that
   setup); only terminate once you're done with an instance entirely and
   everything you need is already pushed to S3.
<img src="../docs-assets/stop-instance.png" alt="AWS console screenshot" width="800">