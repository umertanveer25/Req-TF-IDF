"""
Avalanche Fuji Testnet Interaction & Verification Suite for Req-TF-IDF
Target Network: Avalanche Fuji C-Chain (Chain ID: 43113)
RPC: https://api.avax-test.network/ext/bc/C/rpc
Faucet: https://core.app/tools/testnet-faucet/ or https://faucet.avax.network/

This script:
1. Connects directly to Avalanche Fuji C-Chain.
2. Checks wallet balance.
3. Computes the Keccak-256 requirement commitment hash for verified specifications.
4. Prepares transaction payload ready for on-chain broadcast to RequirementsRegistry.sol.
"""

import sys
import os
import json
from web3 import Web3
from eth_account import Account

FUJI_RPC = "https://api.avax-test.network/ext/bc/C/rpc"
CHAIN_ID = 43113

def test_fuji_environment(private_key=None):
    w3 = Web3(Web3.HTTPProvider(FUJI_RPC))
    print("=" * 80)
    print("AVALANCHE FUJI TESTNET VERIFICATION HARNESS")
    print("=" * 80)
    print(f"Network: Avalanche Fuji C-Chain")
    print(f"RPC Endpoint: {FUJI_RPC}")
    print(f"Chain ID: {w3.eth.chain_id} (Expected 43113)")
    print(f"Connected: {w3.is_connected()}")
    print(f"Latest Block: {w3.eth.block_number}")
    print(f"Current Gas Price: {w3.eth.gas_price} wei")

    if not private_key:
        # Create or use deterministic burner wallet
        acc = Account.create()
        print("\n[NOTE] No private key passed. Generated test wallet:")
        print(f"  Address: {acc.address}")
        print(f"  Private Key: {acc.key.hex()}")
        print("\nTo fund this address with testnet AVAX, visit the official faucet:")
        print(f"  --> https://core.app/tools/testnet-faucet/ (Select Fuji Testnet)")
        wallet_address = acc.address
    else:
        acc = Account.from_key(private_key)
        wallet_address = acc.address
        print(f"\nLoaded Wallet Address: {wallet_address}")

    bal = w3.eth.get_balance(wallet_address)
    avax_bal = w3.from_wei(bal, 'ether')
    print(f"Wallet Balance: {avax_bal} AVAX (Fuji)")

    # Simulate hashing a requirement with Keccak-256 for RequirementsRegistry.sol
    spec_text = "Live Block Feed: real-time C-Chain block explorer with 2-second polling and inline transaction inspection"
    project_id = "arminreiter-avaxtoolkit-v1"
    quality_axis = 1 # Performance

    # abi.encodePacked(projectId, requirementText, qualityAxis)
    hash_bytes = Web3.solidity_keccak(
        ['string', 'string', 'uint8'],
        [project_id, spec_text, quality_axis]
    )
    print("\n[KECCAK-256 COMMITMENT]")
    print(f"Project ID: {project_id}")
    print(f"Specification: {spec_text[:60]}...")
    print(f"Quality Axis: Performance (Enum: 1)")
    print(f"On-Chain Hash: {hash_bytes.hex()}")

    print("\n" + "=" * 80)
    return {
        "connected": w3.is_connected(),
        "chain_id": w3.eth.chain_id,
        "block_number": w3.eth.block_number,
        "address": wallet_address,
        "balance_avax": float(avax_bal),
        "sample_hash": hash_bytes.hex()
    }

if __name__ == "__main__":
    pk = os.environ.get("FUJI_PRIVATE_KEY", None)
    test_fuji_environment(pk)
