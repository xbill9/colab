set -e
cd ~/flexrun
sudo docker run -d --name drafters --privileged --net=host -v ~/flexrun:/work -w /work python:3.13 \
  bash -c 'pip install -q --root-user-action=ignore nbclient ipykernel huggingface_hub libtpu && pip list 2>/dev/null | grep -iE "libtpu|huggingface" && python -u run_nb.py' 
