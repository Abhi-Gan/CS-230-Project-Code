https://docs.google.com/document/d/1VaSA4zlzKftwRTF6uFVVi7tIYKcM5ND72wALlWN-Dsw/edit?tab=t.0

AWS Setup Instructions
This guide covers launching an AWS GPU instance, running the neural-style example, transferring files, keeping jobs running with tmux, and using Jupyter through an SSH tunnel.
The example uses an Ubuntu base GPU image with a separate Python 3.12 and TensorFlow environment.
1 Prepare your AWS account
Account and course credits
Create or sign in to your AWS account.
Follow the current CS230 Ed announcement to request course GPU credits. Course staff determine eligibility and distribution.
Check your AWS account plan before redeeming a credit code. Free account plans do not accept other promotional credits. If the course provides promotional credit codes, use the Paid account plan.
In Billing and Cost Management → Credits, redeem your code and check its balance, expiration date, and covered services.
Check your bills regularly and set a budget alert.
Credits do not guarantee that all usage is free. Charges can apply after credits expire or run out, or for services the credits do not cover. Budget alerts do not automatically stop an instance.
Request the GPU quota
Select US West (Oregon), also called us-west-2.
Open Service Quotas → Amazon EC2.
Find Running On-Demand G and VT instances.
Request a total quota of at least 4 vCPUs for one g4dn.xlarge, assuming no other instances or reservations consume that quota.
Suggested request description:
Training neural networks for the Stanford CS230 deep learning class. I need one g4dn.xlarge instance in us-west-2, which requires 4 vCPUs.
Quota approval can take time. A quota increase permits usage; it does not provide credits or reserve GPU capacity.
Command conventions
Commands labeled local computer run on your laptop or desktop.
Commands labeled AWS instance run after connecting over SSH.
Replace PUBLIC_DNS with your instance’s current public DNS name.
Change example filenames and local paths to match your computer.
A backslash at the end of a command line continues the command onto the next line.
The local shell examples use macOS, Linux, or Windows Subsystem for Linux (WSL). For native Windows SSH, follow the AWS instructions for SSH and private-key permissions.
2 Launch the GPU instance
In the AWS console, select US West (Oregon), open EC2, and choose Launch instance.
Setting
Value
Name
CS230 Project Instance
Amazon Machine Image
Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04), latest dated release
Image publisher
Amazon
Architecture
x86_64
Instance type
g4dn.xlarge
Purchase option
On-Demand
Key pair
Create an RSA key pair named cs230 and download the .pem file
Network
Default VPC and a public subnet with an internet gateway, if available
Auto-assign public IP
Enable
Security group
Inbound SSH, TCP port 22, source My IP
Storage
Keep the AMI root EBS volume at its default size or larger; use gp3 where offered

The g4dn.xlarge has 4 vCPUs, 16 GiB of system memory, and one NVIDIA T4 GPU with 16 GiB of GPU memory.
The base image provides the NVIDIA driver. You will install the example’s Python environment separately.
Select the official image
Search for the AMI name above and confirm the Amazon publisher and x86_64 architecture.
Use the official AWS image page to check current releases. It also provides a query for finding the latest regional AMI ID.
Check access and launch
Allow SSH only from your current public IP address.
Keep port 8888 closed. Jupyter will connect through an SSH tunnel.
If your internet connection or public IP changes, update the security group’s SSH source.
If your account has no default VPC or public subnet, follow your course or account administrator’s networking instructions.
Review the estimated charges and launch one instance.
Wait until the instance is Running and its status checks pass. Open the instance details, then Connect → SSH client, to find the current public DNS name and suggested SSH command.
Keep the .pem file private. AWS does not provide another download of the same private key.
3 Connect using SSH
On your local computer
If your downloaded key is named cs230.pem, run:
mkdir -p "$HOME/.ssh"

mv "$HOME/Downloads/cs230.pem" "$HOME/.ssh/cs230.pem"

chmod 700 "$HOME/.ssh"
chmod 400 "$HOME/.ssh/cs230.pem"

ssh -i "$HOME/.ssh/cs230.pem" ubuntu@PUBLIC_DNS
Change the Downloads path if your browser saved the key elsewhere.
In WSL, a Windows Downloads folder is usually under:
/mnt/c/Users/YOUR_WINDOWS_USER/Downloads
The login name for this Ubuntu image is ubuntu. Verify the server fingerprint before accepting the first connection; AWS explains how to retrieve it in its SSH documentation.
On the AWS instance
Your terminal now runs commands on the remote instance.
Check that the NVIDIA driver sees the GPU and inspect the available disk space:
nvidia-smi
df -h /
Allow roughly 20 GiB of free working space for package downloads, the environment, caches, and model weights. This is a planning allowance; larger projects need more space.
Install the command-line tools used below:
sudo apt-get update
sudo apt-get install -y git curl tmux
Install uv
uv manages Python and the project environment. Download and run the official installer:
curl -LsSf https://astral.sh/uv/install.sh -o uv-install.sh

sh uv-install.sh
rm uv-install.sh

. "$HOME/.local/bin/env"

uv --version
You can inspect uv-install.sh before running it.
If uv is still not found, reconnect over SSH and try uv --version again.
Reconnect later
Run the SSH command again using the instance’s current address.
After stopping and restarting an instance, AWS usually assigns a new public IPv4 address. Update PUBLIC_DNS accordingly.
4 Prepare and test the neural-style model
Run this section on the AWS instance.
These instructions use a pinned repository revision and its dependency lockfile, with Python 3.12 and TensorFlow 2.19.0.
Clone the repository and install dependencies
cd "$HOME"

git clone https://github.com/anishathalye/neural-style.git

cd neural-style

git checkout --detach d0a114879c1c69086e5f812f3432be634e29db5e

uv sync --locked --python 3.12 --no-dev

uv pip install --python .venv/bin/python \
  'tensorflow[and-cuda]==2.19.0'

uv pip check --python .venv/bin/python
A detached HEAD message is expected when checking out this pinned revision.
Use .venv/bin/python throughout the tutorial so every command uses the same environment.
If you rerun uv sync, repeat the CUDA installation and any optional Jupyter installation afterward, because synchronization can remove packages added separately.
Confirm that TensorFlow sees the GPU
.venv/bin/python - <<'PY'
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)

assert gpus, "No GPU detected; fix the setup before training."
PY
Continue only when the GPU list is nonempty.
Passing nvidia-smi alone does not prove that the Python environment can use the GPU.
Download the pretrained weights
curl -fL --retry 3 \
  -o imagenet-vgg-verydeep-19.mat \
  https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat

sha256sum imagenet-vgg-verydeep-19.mat
The download is approximately 535 MB.
Compare the printed SHA256 with the expected checksum:
abdb57167f82a2a1fbab1e1c16ad9373411883f262a1a37ee5db2e6fb0044695
If the checksum differs, download the file again before running the model.
Run a short check
.venv/bin/python neural_style.py \
  --content examples/1-content.jpg \
  --styles examples/1-style.jpg \
  --output smoke.jpg \
  --iterations 1 \
  --width 256
A successful check creates smoke.jpg. This verifies that the model executes; one iteration is not enough to judge image quality.
Do not use the old scipy==1.1 workaround. It conflicts with this repository’s current requirements.
5 Run the full model with tmux
tmux keeps a terminal session alive when SSH disconnects. It does not keep a job running if you stop, reboot, or terminate the instance.
Start a tmux session on AWS
tmux new -s cs230

cd "$HOME/neural-style"
Run the full example inside tmux
.venv/bin/python neural_style.py \
  --content examples/1-content.jpg \
  --styles examples/1-style.jpg \
  --output output.jpg \
  --iterations 1000
When the command finishes, output.jpg will be in ~/neural-style.
Detach and reconnect
To detach from tmux:
Press Ctrl+b.
Release both keys.
Press d.
You can then close SSH while the job continues.
After reconnecting over SSH, list sessions and return to your session:
tmux ls

tmux attach -t cs230
Use Ctrl+c to interrupt a running command when needed. Type exit to close an idle tmux shell after the job finishes.
6 Copy files between your computer and AWS
Run these commands on your local computer, in a separate terminal or after exiting SSH.
Replace PUBLIC_DNS with the current instance address and adapt the local paths.
Download the output image
scp -i "$HOME/.ssh/cs230.pem" \
  ubuntu@PUBLIC_DNS:~/neural-style/output.jpg \
  "$HOME/Downloads/"
Download a folder
scp -i "$HOME/.ssh/cs230.pem" -r \
  ubuntu@PUBLIC_DNS:~/neural-style/examples \
  "$HOME/Downloads/"
Upload a file
scp -i "$HOME/.ssh/cs230.pem" \
  "$HOME/Downloads/my-image.jpg" \
  ubuntu@PUBLIC_DNS:~/neural-style/
Upload a folder
scp -i "$HOME/.ssh/cs230.pem" -r \
  ./my-project \
  ubuntu@PUBLIC_DNS:~/
To download an entire project, use scp -r with its remote folder. Copy only the files you need when the project contains a large .venv, dataset, or weights file.
Keep a separate backup of your code and results.
7 Optional Jupyter through an SSH tunnel
This section runs JupyterLab on AWS and opens it through localhost on your computer.
Keep port 8888 closed in the EC2 security group. SSH on port 22 carries the connection.
Start Jupyter on the AWS instance
Use the same environment as the model so the notebook kernel can access TensorFlow and its CUDA dependencies:
cd "$HOME/neural-style"

uv pip install --python .venv/bin/python \
  'tensorflow[and-cuda]==2.19.0' \
  jupyterlab \
  ipykernel

.venv/bin/python -m ipykernel install --user \
  --name cs230-neural-style \
  --display-name "CS230 neural style"

.venv/bin/python -m jupyterlab \
  --no-browser \
  --ip=127.0.0.1 \
  --port=8888 \
  --ServerApp.port_retries=0
Keep this terminal open, or start Jupyter inside a tmux session.
Leave the default token authentication enabled. Jupyter prints a localhost URL containing a token. Keep the token private.
Create the tunnel on your local computer
Open another local terminal:
ssh -i "$HOME/.ssh/cs230.pem" -N \
  -L 127.0.0.1:8888:127.0.0.1:8888 \
  ubuntu@PUBLIC_DNS
Keep this tunnel running while you use Jupyter.
Open the following address in your local browser:
http://localhost:8888/lab
Paste the token printed in the AWS terminal. You can also open the localhost URL containing the token that Jupyter printed.
Select the CS230 neural style kernel.
Check the notebook kernel
Run this Python cell before doing GPU work:
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print(gpus)

assert gpus, "The selected notebook kernel cannot see a GPU."
If local port 8888 is already in use
Use local port 8889 instead:
ssh -i "$HOME/.ssh/cs230.pem" -N \
  -L 127.0.0.1:8889:127.0.0.1:8888 \
  ubuntu@PUBLIC_DNS
Then open:
http://localhost:8889/lab
The remote Jupyter port remains 8888.
Finish the notebook session
Save your notebook and shut down its kernels.
Stop the Jupyter server with Ctrl+c in its terminal, confirming shutdown if asked.
Stop the local SSH tunnel with Ctrl+c.
Stop the EC2 instance when all jobs are finished.
8 Stop the instance when finished
Save your work and back up important results.
In the EC2 console:
Select your instance.
Choose Instance state → Stop instance.
Wait until the state is Stopped.
Closing SSH, detaching tmux, or shutting down Jupyter does not stop EC2 compute charges.
Stopping an instance:
Preserves its EBS-backed disks.
Ends running processes.
Erases RAM and temporary instance-store data.
Usually causes its automatically assigned public IP address to change when restarted.
EBS storage continues to incur charges while the instance is stopped. Retained Elastic IP addresses can also incur charges.
Use Terminate only when you are finished with the instance and have backed up everything you need. Termination is permanent, and volumes configured for deletion can be deleted with it.
9 Troubleshooting
Problem
What to check
vCPU limit exceeded
Check the applied Running On-Demand G and VT instances quota in us-west-2. One g4dn.xlarge needs 4 vCPUs of available quota.
Insufficient capacity
Try another Availability Zone in the same region or retry later. Quota approval does not guarantee capacity.
SSH times out
Check instance state, status checks, current public address, public subnet route, and inbound SSH from your current public IP.
Permission denied publickey
Use ubuntu and the matching .pem file. On macOS, Linux, or WSL, check chmod 400 on the key.
nvidia-smi fails
Confirm the instance has a GPU and uses the intended NVIDIA-driver AMI. Fix the driver before changing Python packages.
TensorFlow reports no GPU
Run the check with .venv/bin/python. Repeat the TensorFlow CUDA-extra installation, then consult TensorFlow’s GPU troubleshooting instructions if needed.
Import or dependency error
Check the pinned repository revision and Python 3.12 environment. Do not downgrade SciPy to 1.1.
No space left on device
Run df -h /. Check package caches and expand EBS and its filesystem if necessary.
Jupyter does not load
Check that the server and SSH tunnel are running, the ports match, and you are using the correct token.

When requesting course support, include the region, AMI name, instance type, exact error, and results of nvidia-smi and the TensorFlow GPU check.
Never post private keys, AWS access keys, passwords, or Jupyter tokens.
References
CS230 project resources and GPU credits
AWS account plans and promotional credits
Amazon EC2 On-Demand quotas
EC2 accelerated computing specifications
AWS Deep Learning Base GPU AMI for Ubuntu 24.04
AWS SSH and file-transfer instructions
uv installation
uv locking and syncing
Pinned neural-style repository
TensorFlow installation and GPU troubleshooting
AWS Jupyter SSH tunnel instructions
tmux getting started
EC2 stop and start behavior
