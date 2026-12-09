#!/usr/bin/env bash
# Download official Unitree G1 12-DoF & 23-DoF MJCF + STL meshes from unitree_rl_gym
# into ./assets_robots/g1_description without bloating this repository with third-party binaries.
set -euo pipefail

OUT_DIR="${1:-assets_robots/g1_description}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[1/3] Sparse-cloning unitree_rl_gym G1 robot descriptions..."
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/unitreerobotics/unitree_rl_gym.git "${TMP_DIR}/unitree_rl_gym"
cd "${TMP_DIR}/unitree_rl_gym"
git sparse-checkout set resources/robots/g1_description

echo "[2/3] Copying g1_12dof.xml, g1_23dof.xml, scene.xml, and STL meshes to ${OUT_DIR}..."
cd - >/dev/null
mkdir -p "${OUT_DIR}/meshes"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml" "${OUT_DIR}/"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/g1_23dof.xml" "${OUT_DIR}/"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/scene.xml" "${OUT_DIR}/"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/meshes/"*.STL "${OUT_DIR}/meshes/"

echo "[3/3] Done! Verified files in ${OUT_DIR}:"
ls -lh "${OUT_DIR}/g1_12dof.xml" "${OUT_DIR}/g1_23dof.xml"
echo "Total STL meshes: $(ls -1 "${OUT_DIR}/meshes" | wc -l | tr -d ' ')"
