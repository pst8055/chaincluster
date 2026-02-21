"""Configuration and API key management for ChainCluster."""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field

# Default config directory
CONFIG_DIR = Path.home() / ".chaincluster"
CONFIG_FILE = CONFIG_DIR / "config.json"
ENV_FILE = Path(".env")

# ---------------------------------------------------------------------------
# Supported chains registry
# ---------------------------------------------------------------------------

SUPPORTED_CHAINS = {
    # UTXO-based chains (Bitcoin heuristics apply)
    "btc": {"name": "bitcoin", "model": "utxo", "display": "Bitcoin (BTC)"},
    "ltc": {"name": "litecoin", "model": "utxo", "display": "Litecoin (LTC)"},
    "bch": {"name": "bitcoin_cash", "model": "utxo", "display": "Bitcoin Cash (BCH)"},
    "doge": {"name": "dogecoin", "model": "utxo", "display": "Dogecoin (DOGE)"},

    # EVM-based chains (Ethereum heuristics apply)
    "eth": {"name": "ethereum", "model": "evm", "display": "Ethereum (ETH)"},
    "bsc": {"name": "bsc", "model": "evm", "display": "BNB Smart Chain (BSC)"},
    "polygon": {"name": "polygon", "model": "evm", "display": "Polygon (MATIC)"},
    "arbitrum": {"name": "arbitrum", "model": "evm", "display": "Arbitrum (ARB)"},
    "avalanche": {"name": "avalanche", "model": "evm", "display": "Avalanche (AVAX)"},
    "base": {"name": "base", "model": "evm", "display": "Base"},
    "optimism": {"name": "optimism", "model": "evm", "display": "Optimism (OP)"},

    # Unique chain architectures
    "sol": {"name": "solana", "model": "solana", "display": "Solana (SOL)"},
    "trx": {"name": "tron", "model": "tron", "display": "Tron (TRX)"},
    "xrp": {"name": "xrp", "model": "xrp", "display": "XRP Ledger (XRP)"},

    # Privacy coins (probabilistic analysis — lower confidence than transparent chains)
    "xmr": {"name": "monero", "model": "monero", "display": "Monero (XMR) [probabilistic]"},
    "zec": {"name": "zcash", "model": "zcash", "display": "Zcash (ZEC)"},

    # Extended UTXO / DAG chains
    "ada": {"name": "cardano", "model": "cardano", "display": "Cardano (ADA)"},
    "kas": {"name": "kaspa", "model": "kaspa", "display": "Kaspa (KAS)"},

    # Account-based L1 chains
    "ton": {"name": "ton", "model": "ton", "display": "Toncoin (TON)"},
    "dot": {"name": "polkadot", "model": "substrate", "display": "Polkadot (DOT)"},
    "xlm": {"name": "stellar", "model": "stellar", "display": "Stellar (XLM)"},
    "atom": {"name": "cosmos", "model": "cosmos", "display": "Cosmos (ATOM)"},
    "near": {"name": "near", "model": "near", "display": "NEAR Protocol (NEAR)"},
    "sui": {"name": "sui", "model": "sui", "display": "Sui (SUI)"},
    "apt": {"name": "aptos", "model": "aptos", "display": "Aptos (APT)"},
    "hbar": {"name": "hedera", "model": "hedera", "display": "Hedera (HBAR)"},
    "algo": {"name": "algorand", "model": "algorand", "display": "Algorand (ALGO)"},
    "icp": {"name": "icp", "model": "icp", "display": "Internet Computer (ICP)"},
}

CHAIN_ALIASES = {v["name"]: k for k, v in SUPPORTED_CHAINS.items()}


def get_chain_id(chain_input: str) -> str:
    """Resolve a chain input (ticker or name) to a canonical chain ID."""
    lower = chain_input.lower().strip()
    if lower in SUPPORTED_CHAINS:
        return lower
    if lower in CHAIN_ALIASES:
        return CHAIN_ALIASES[lower]
    raise ValueError(
        f"Unsupported chain: {chain_input!r}. "
        f"Supported: {', '.join(SUPPORTED_CHAINS.keys())}"
    )


def get_chain_model(chain_id: str) -> str:
    """Return the chain model type: 'utxo', 'evm', 'solana', 'tron', or 'xrp'."""
    return SUPPORTED_CHAINS[chain_id]["model"]


@dataclass
class APIConfig:
    """API configuration for blockchain data sources."""

    # Bitcoin
    blockstream_url: str = "https://blockstream.info/api"
    mempool_url: str = "https://mempool.space/api"
    blockstream_rps: float = 10.0
    mempool_rps: float = 0.17  # 10 per minute

    # Litecoin
    litecoin_url: str = "https://litecoinspace.org/api"
    litecoin_rps: float = 10.0

    # Bitcoin Cash / Dogecoin (Blockchair)
    blockchair_url: str = "https://api.blockchair.com"
    blockchair_rps: float = 0.5  # 30 per minute free tier

    # Ethereum + EVM chains
    etherscan_key: str = ""
    etherscan_url: str = "https://api.etherscan.io/api"
    etherscan_rps: float = 5.0

    # EVM chain API keys (loaded from env)
    bscscan_key: str = ""
    polygonscan_key: str = ""
    arbiscan_key: str = ""
    snowscan_key: str = ""
    basescan_key: str = ""
    optimism_key: str = ""

    # Solana
    solana_rpc_url: str = "https://api.mainnet-beta.solana.com"
    solana_rps: float = 10.0

    # Tron
    trongrid_url: str = "https://api.trongrid.io"
    trongrid_rps: float = 15.0

    # XRP
    xrpl_url: str = "https://s1.ripple.com:51234"
    xrpl_rps: float = 5.0

    # Monero (privacy coin — probabilistic analysis only)
    monero_daemon_url: str = "http://node.moneroworld.com:18089"
    monero_explorer_url: str = "https://xmrchain.net"
    monero_rps: float = 2.0

    # Zcash
    zcash_blockchair_url: str = "https://api.blockchair.com/zcash"
    zcash_rps: float = 0.5  # Blockchair free tier

    # Cardano
    blockfrost_url: str = "https://cardano-mainnet.blockfrost.io/api/v0"
    blockfrost_key: str = ""
    blockfrost_rps: float = 10.0

    # Kaspa
    kaspa_url: str = "https://api.kaspa.org"
    kaspa_rps: float = 5.0

    # TON
    toncenter_url: str = "https://toncenter.com/api/v2"
    toncenter_key: str = ""
    toncenter_rps: float = 10.0

    # Polkadot
    subscan_url: str = "https://polkadot.api.subscan.io"
    subscan_key: str = ""
    subscan_rps: float = 5.0

    # Stellar
    horizon_url: str = "https://horizon.stellar.org"
    horizon_rps: float = 10.0

    # Cosmos
    cosmos_rest_url: str = "https://rest.cosmos.directory/cosmoshub"
    cosmos_rps: float = 5.0

    # NEAR
    near_rpc_url: str = "https://rpc.mainnet.near.org"
    near_rps: float = 10.0

    # Sui
    sui_rpc_url: str = "https://fullnode.mainnet.sui.io"
    sui_rps: float = 10.0

    # Aptos
    aptos_url: str = "https://fullnode.mainnet.aptoslabs.com/v1"
    aptos_rps: float = 10.0

    # Hedera
    hedera_mirror_url: str = "https://mainnet-public.mirrornode.hedera.com/api/v1"
    hedera_rps: float = 10.0

    # Algorand
    algod_url: str = "https://mainnet-api.algonode.cloud"
    indexer_url: str = "https://mainnet-idx.algonode.cloud"
    algorand_rps: float = 10.0

    # Internet Computer
    icp_rosetta_url: str = "https://rosetta-api.internetcomputer.org"
    icp_rps: float = 5.0


@dataclass
class ClusterConfig:
    """Clustering engine configuration."""

    confidence_threshold: float = 0.6
    max_depth: int = 3
    max_cluster_size: int = 10000
    coinjoin_detection: bool = True
    change_detection: bool = True
    enabled_heuristics: list = field(default_factory=list)


@dataclass
class StorageConfig:
    """Storage configuration."""

    db_path: str = "chaincluster.db"
    export_dir: str = "output"
    cache_ttl: int = 3600  # seconds


@dataclass
class ChainClusterConfig:
    """Root configuration object."""

    api: APIConfig = field(default_factory=APIConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    use_sample_data: bool = False
    sample_data_dir: str = "sample_data"


def load_config(config_path: str = None) -> ChainClusterConfig:
    """Load configuration from file, env vars, and defaults."""
    config = ChainClusterConfig()

    # Load from .env if python-dotenv available
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    # Load from config file
    path = Path(config_path) if config_path else CONFIG_FILE
    if path.exists():
        with open(path, "r") as f:
            data = json.load(f)
        if "api" in data:
            for k, v in data["api"].items():
                if hasattr(config.api, k):
                    setattr(config.api, k, v)
        if "cluster" in data:
            for k, v in data["cluster"].items():
                if hasattr(config.cluster, k):
                    setattr(config.cluster, k, v)
        if "storage" in data:
            for k, v in data["storage"].items():
                if hasattr(config.storage, k):
                    setattr(config.storage, k, v)

    # Environment variable overrides — API keys
    env_key_map = {
        "ETHERSCAN_API_KEY": "etherscan_key",
        "BSCSCAN_API_KEY": "bscscan_key",
        "POLYGONSCAN_API_KEY": "polygonscan_key",
        "ARBISCAN_API_KEY": "arbiscan_key",
        "SNOWSCAN_API_KEY": "snowscan_key",
        "BASESCAN_API_KEY": "basescan_key",
        "OPTIMISM_API_KEY": "optimism_key",
        "BLOCKFROST_API_KEY": "blockfrost_key",
        "TONCENTER_API_KEY": "toncenter_key",
        "SUBSCAN_API_KEY": "subscan_key",
    }
    for env_var, attr in env_key_map.items():
        val = os.getenv(env_var)
        if val:
            setattr(config.api, attr, val)

    # Engine overrides
    if os.getenv("CHAINCLUSTER_CONFIDENCE"):
        config.cluster.confidence_threshold = float(os.getenv("CHAINCLUSTER_CONFIDENCE"))
    if os.getenv("CHAINCLUSTER_MAX_DEPTH"):
        config.cluster.max_depth = int(os.getenv("CHAINCLUSTER_MAX_DEPTH"))
    if os.getenv("CHAINCLUSTER_DB_PATH"):
        config.storage.db_path = os.getenv("CHAINCLUSTER_DB_PATH")

    return config


def save_config(config: ChainClusterConfig, config_path: str = None):
    """Save configuration to file."""
    path = Path(config_path) if config_path else CONFIG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "api": {
            "etherscan_key": config.api.etherscan_key,
            "blockstream_url": config.api.blockstream_url,
            "mempool_url": config.api.mempool_url,
            "etherscan_url": config.api.etherscan_url,
            "bscscan_key": config.api.bscscan_key,
            "polygonscan_key": config.api.polygonscan_key,
            "arbiscan_key": config.api.arbiscan_key,
            "snowscan_key": config.api.snowscan_key,
            "basescan_key": config.api.basescan_key,
            "optimism_key": config.api.optimism_key,
            "solana_rpc_url": config.api.solana_rpc_url,
            "trongrid_url": config.api.trongrid_url,
            "xrpl_url": config.api.xrpl_url,
        },
        "cluster": {
            "confidence_threshold": config.cluster.confidence_threshold,
            "max_depth": config.cluster.max_depth,
            "max_cluster_size": config.cluster.max_cluster_size,
            "coinjoin_detection": config.cluster.coinjoin_detection,
        },
        "storage": {
            "db_path": config.storage.db_path,
            "export_dir": config.storage.export_dir,
        },
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)
