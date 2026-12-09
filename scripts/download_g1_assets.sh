#!/usr/bin/env bash
# Download official Unitree G1 12-DoF MJCF + STL meshes from unitree_rl_gym
# into ./assets_robots/g1_12dof without bloating this repository with third-party binaries.
set -euo pipefail

OUT_DIR="${1:-assets_robots/g1_12dof}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[1/3] Sparse-cloning unitree_rl_gym G1 12-DoF assets..."
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/unitreerobotics/unitree_rl_gym.git "${TMP_DIR}/unitree_rl_gym"
cd "${TMP_DIR}/unitree_rl_gym"
git sparse-checkout set resources/robots/g1_description

echo "[2/3] Copying g1_12dof.xml, scene.xml, and 27 STL meshes to ${OUT_DIR}..."
cd - >/dev/null
mkdir -p "${OUT_DIR}/meshes"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml" "${OUT_DIR}/"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/scene.xml" "${OUT_DIR}/"
cp "${TMP_DIR}/unitree_rl_gym/resources/robots/g1_description/meshes/"*.STL "${OUT_DIR}/meshes/"

echo "[3/3] Done! Verified files in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
echo "Total meshes: $(ls -1 "${OUT_DIR}/meshes" | wc -l | tr -d ' ')"
