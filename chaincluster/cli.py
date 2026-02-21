"""Click CLI entry point for ChainCluster."""

import json
import sys
import logging
from pathlib import Path

import click

from chaincluster.config import (
    load_config,
    ChainClusterConfig,
    SUPPORTED_CHAINS,
    get_chain_id,
    get_chain_model,
)

# All supported chain tickers for CLI choices
CHAIN_CHOICES = sorted(SUPPORTED_CHAINS.keys())


@click.group()
@click.option("--config", "-c", default=None, help="Path to config file")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--sample-data", is_flag=True, help="Use pre-fetched sample data")
@click.pass_context
def main(ctx, config, verbose, sample_data):
    """ChainCluster - Multi-chain cryptocurrency wallet clustering toolkit.

    Supported chains: BTC, LTC, BCH, DOGE, ETH, BSC, Polygon, Arbitrum,
    Avalanche, Base, Optimism, SOL, TRX, XRP
    """
    ctx.ensure_object(dict)
    cfg = load_config(config)
    cfg.use_sample_data = sample_data
    ctx.obj["config"] = cfg
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(name)s | %(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# Engine setup — resolves chain to correct adapter + heuristics
# ---------------------------------------------------------------------------

def _setup_engine(cfg, chain):
    """Set up cluster engine with appropriate adapters and heuristics."""
    from chaincluster.core.cluster_engine import ClusterEngine

    chain_id = get_chain_id(chain)
    model = get_chain_model(chain_id)
    engine = ClusterEngine(cfg)

    if model == "utxo":
        _setup_utxo_engine(engine, cfg, chain_id)
    elif model == "evm":
        _setup_evm_engine(engine, cfg, chain_id)
    elif model == "solana":
        _setup_solana_engine(engine, cfg)
    elif model == "tron":
        _setup_tron_engine(engine, cfg)
    elif model == "xrp":
        _setup_xrp_engine(engine, cfg)
    elif model == "monero":
        _setup_monero_engine(engine, cfg)
    elif model == "zcash":
        _setup_zcash_engine(engine, cfg)
    elif model == "cardano":
        _setup_cardano_engine(engine, cfg)
    elif model == "kaspa":
        _setup_kaspa_engine(engine, cfg)
    elif model == "ton":
        _setup_ton_engine(engine, cfg)
    elif model == "substrate":
        _setup_polkadot_engine(engine, cfg)
    elif model == "stellar":
        _setup_stellar_engine(engine, cfg)
    elif model == "cosmos":
        _setup_cosmos_engine(engine, cfg)
    elif model == "near":
        _setup_near_engine(engine, cfg)
    elif model == "sui":
        _setup_sui_engine(engine, cfg)
    elif model == "aptos":
        _setup_aptos_engine(engine, cfg)
    elif model == "hedera":
        _setup_hedera_engine(engine, cfg)
    elif model == "algorand":
        _setup_algorand_engine(engine, cfg)
    elif model == "icp":
        _setup_icp_engine(engine, cfg)
    else:
        raise ValueError(f"Unsupported chain model: {model!r} (chain: {chain_id})")

    return engine


def _setup_utxo_engine(engine, cfg, chain_id):
    """Register UTXO adapter and Bitcoin-family heuristics."""
    from chaincluster.heuristics.bitcoin.common_input import CommonInputHeuristic
    from chaincluster.heuristics.bitcoin.change_detection import ChangeDetectionHeuristic
    from chaincluster.heuristics.bitcoin.coinjoin_detect import CoinJoinDetector
    from chaincluster.heuristics.bitcoin.peel_chain import PeelChainHeuristic
    from chaincluster.heuristics.bitcoin.exchange_patterns import ExchangePatternHeuristic

    adapter = _get_utxo_adapter(cfg, chain_id)
    engine.register_adapter(adapter)

    coinjoin = CoinJoinDetector()
    engine.register_heuristic(coinjoin)
    engine.register_heuristic(CommonInputHeuristic(coinjoin_detector=coinjoin))
    engine.register_heuristic(ChangeDetectionHeuristic())
    engine.register_heuristic(PeelChainHeuristic(adapter=adapter))
    engine.register_heuristic(ExchangePatternHeuristic())


def _get_utxo_adapter(cfg, chain_id):
    """Return the correct UTXO adapter for the given chain."""
    if chain_id == "btc":
        from chaincluster.adapters.bitcoin import BitcoinAdapter, BitcoinSampleAdapter
        return BitcoinSampleAdapter(cfg) if cfg.use_sample_data else BitcoinAdapter(cfg)
    elif chain_id == "ltc":
        from chaincluster.adapters.litecoin import LitecoinAdapter, LitecoinSampleAdapter
        return LitecoinSampleAdapter(cfg) if cfg.use_sample_data else LitecoinAdapter(cfg)
    elif chain_id == "bch":
        from chaincluster.adapters.bitcoin_cash import BitcoinCashAdapter, BitcoinCashSampleAdapter
        return BitcoinCashSampleAdapter(cfg) if cfg.use_sample_data else BitcoinCashAdapter(cfg)
    elif chain_id == "doge":
        from chaincluster.adapters.dogecoin import DogecoinAdapter, DogecoinSampleAdapter
        return DogecoinSampleAdapter(cfg) if cfg.use_sample_data else DogecoinAdapter(cfg)
    else:
        raise ValueError(f"No UTXO adapter available for chain: {chain_id}")


def _setup_evm_engine(engine, cfg, chain_id):
    """Register EVM adapter and Ethereum-family heuristics."""
    from chaincluster.heuristics.ethereum.contract_cluster import ContractClusterHeuristic
    from chaincluster.heuristics.ethereum.token_graph import TokenGraphHeuristic
    from chaincluster.heuristics.ethereum.ens_correlation import ENSCorrelationHeuristic
    from chaincluster.heuristics.ethereum.dex_patterns import DEXPatternHeuristic
    from chaincluster.heuristics.ethereum.behavioral import BehavioralHeuristic

    adapter = _get_evm_adapter(cfg, chain_id)
    engine.register_adapter(adapter)

    engine.register_heuristic(ContractClusterHeuristic())
    engine.register_heuristic(TokenGraphHeuristic())
    engine.register_heuristic(ENSCorrelationHeuristic())
    engine.register_heuristic(DEXPatternHeuristic())
    engine.register_heuristic(BehavioralHeuristic())


def _get_evm_adapter(cfg, chain_id):
    """Return the correct EVM adapter for the given chain."""
    if chain_id == "eth":
        from chaincluster.adapters.ethereum import EthereumAdapter, EthereumSampleAdapter
        return EthereumSampleAdapter(cfg) if cfg.use_sample_data else EthereumAdapter(cfg)
    else:
        from chaincluster.adapters.evm import EVMAdapter, EVMSampleAdapter
        if cfg.use_sample_data:
            return EVMSampleAdapter(chain_id, cfg)
        return EVMAdapter(chain_id, cfg)


def _setup_solana_engine(engine, cfg):
    """Register Solana adapter and heuristics."""
    from chaincluster.adapters.solana import SolanaAdapter, SolanaSampleAdapter
    from chaincluster.heuristics.solana.program_interaction import ProgramInteractionHeuristic
    from chaincluster.heuristics.solana.token_account import TokenAccountHeuristic
    from chaincluster.heuristics.solana.behavioral import SolanaBehavioralHeuristic

    adapter = SolanaSampleAdapter(cfg) if cfg.use_sample_data else SolanaAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(ProgramInteractionHeuristic())
    engine.register_heuristic(TokenAccountHeuristic())
    engine.register_heuristic(SolanaBehavioralHeuristic())


def _setup_tron_engine(engine, cfg):
    """Register Tron adapter and heuristics."""
    from chaincluster.adapters.tron import TronAdapter, TronSampleAdapter
    from chaincluster.heuristics.tron.trc20_transfer import TRC20TransferHeuristic
    from chaincluster.heuristics.tron.energy_patterns import EnergyPatternHeuristic
    from chaincluster.heuristics.tron.contract_cluster import TronContractClusterHeuristic

    adapter = TronSampleAdapter(cfg) if cfg.use_sample_data else TronAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(TRC20TransferHeuristic())
    engine.register_heuristic(EnergyPatternHeuristic())
    engine.register_heuristic(TronContractClusterHeuristic())


def _setup_xrp_engine(engine, cfg):
    """Register XRP adapter and heuristics."""
    from chaincluster.adapters.xrp import XRPAdapter, XRPSampleAdapter
    from chaincluster.heuristics.xrp.destination_tag import DestinationTagHeuristic
    from chaincluster.heuristics.xrp.trust_line import TrustLineHeuristic
    from chaincluster.heuristics.xrp.payment_channel import PaymentChannelHeuristic

    adapter = XRPSampleAdapter(cfg) if cfg.use_sample_data else XRPAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(DestinationTagHeuristic())
    engine.register_heuristic(TrustLineHeuristic())
    engine.register_heuristic(PaymentChannelHeuristic())


def _setup_monero_engine(engine, cfg):
    """Register Monero adapter and heuristics (probabilistic analysis)."""
    from chaincluster.adapters.monero import MoneroAdapter, MoneroSampleAdapter
    from chaincluster.heuristics.monero.ring_analysis import RingAnalysisHeuristic
    from chaincluster.heuristics.monero.output_merging import OutputMergingHeuristic
    from chaincluster.heuristics.monero.timing_heuristic import TimingHeuristic

    adapter = MoneroSampleAdapter(cfg) if cfg.use_sample_data else MoneroAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(RingAnalysisHeuristic())
    engine.register_heuristic(OutputMergingHeuristic())
    engine.register_heuristic(TimingHeuristic())


def _setup_zcash_engine(engine, cfg):
    """Register Zcash adapter and heuristics."""
    from chaincluster.adapters.zcash import ZcashAdapter, ZcashSampleAdapter
    from chaincluster.heuristics.zcash.transparent_cluster import TransparentClusterHeuristic
    from chaincluster.heuristics.zcash.pool_transition import PoolTransitionHeuristic
    from chaincluster.heuristics.zcash.fingerprinting import ZcashFingerprintingHeuristic

    adapter = ZcashSampleAdapter(cfg) if cfg.use_sample_data else ZcashAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(TransparentClusterHeuristic())
    engine.register_heuristic(PoolTransitionHeuristic())
    engine.register_heuristic(ZcashFingerprintingHeuristic())


def _setup_cardano_engine(engine, cfg):
    """Register Cardano adapter and heuristics (extended UTXO model)."""
    from chaincluster.adapters.cardano import CardanoAdapter, CardanoSampleAdapter
    from chaincluster.heuristics.cardano.stake_delegation import StakeDelegationHeuristic
    from chaincluster.heuristics.cardano.native_token import NativeTokenHeuristic
    from chaincluster.heuristics.cardano.utxo_cluster import CardanoUTXOHeuristic

    adapter = CardanoSampleAdapter(cfg) if cfg.use_sample_data else CardanoAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(StakeDelegationHeuristic())
    engine.register_heuristic(NativeTokenHeuristic())
    engine.register_heuristic(CardanoUTXOHeuristic())


def _setup_kaspa_engine(engine, cfg):
    """Register Kaspa adapter and heuristics (UTXO/DAG model)."""
    from chaincluster.adapters.kaspa import KaspaAdapter, KaspaSampleAdapter
    from chaincluster.heuristics.kaspa.utxo_dag import KaspaUTXOHeuristic
    from chaincluster.heuristics.kaspa.coinbase_cluster import CoinbaseClusterHeuristic
    from chaincluster.heuristics.kaspa.behavioral import KaspaBehavioralHeuristic

    adapter = KaspaSampleAdapter(cfg) if cfg.use_sample_data else KaspaAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(KaspaUTXOHeuristic())
    engine.register_heuristic(CoinbaseClusterHeuristic())
    engine.register_heuristic(KaspaBehavioralHeuristic())


def _setup_ton_engine(engine, cfg):
    """Register TON adapter and heuristics."""
    from chaincluster.adapters.ton import TONAdapter, TONSampleAdapter
    from chaincluster.heuristics.ton.jetton_transfer import JettonTransferHeuristic
    from chaincluster.heuristics.ton.contract_interaction import TONContractHeuristic
    from chaincluster.heuristics.ton.behavioral import TONBehavioralHeuristic

    adapter = TONSampleAdapter(cfg) if cfg.use_sample_data else TONAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(JettonTransferHeuristic())
    engine.register_heuristic(TONContractHeuristic())
    engine.register_heuristic(TONBehavioralHeuristic())


def _setup_polkadot_engine(engine, cfg):
    """Register Polkadot adapter and heuristics (Substrate model)."""
    from chaincluster.adapters.polkadot import PolkadotAdapter, PolkadotSampleAdapter
    from chaincluster.heuristics.polkadot.staking_nomination import StakingNominationHeuristic
    from chaincluster.heuristics.polkadot.identity_linking import IdentityLinkingHeuristic
    from chaincluster.heuristics.polkadot.xcm_transfer import XCMTransferHeuristic

    adapter = PolkadotSampleAdapter(cfg) if cfg.use_sample_data else PolkadotAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(StakingNominationHeuristic())
    engine.register_heuristic(IdentityLinkingHeuristic())
    engine.register_heuristic(XCMTransferHeuristic())


def _setup_stellar_engine(engine, cfg):
    """Register Stellar adapter and heuristics."""
    from chaincluster.adapters.stellar import StellarAdapter, StellarSampleAdapter
    from chaincluster.heuristics.stellar.memo_correlation import MemoCorrelationHeuristic
    from chaincluster.heuristics.stellar.trustline_asset import TrustlineAssetHeuristic
    from chaincluster.heuristics.stellar.path_payment import PathPaymentHeuristic

    adapter = StellarSampleAdapter(cfg) if cfg.use_sample_data else StellarAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(MemoCorrelationHeuristic())
    engine.register_heuristic(TrustlineAssetHeuristic())
    engine.register_heuristic(PathPaymentHeuristic())


def _setup_cosmos_engine(engine, cfg):
    """Register Cosmos adapter and heuristics."""
    from chaincluster.adapters.cosmos import CosmosAdapter, CosmosSampleAdapter
    from chaincluster.heuristics.cosmos.ibc_transfer import IBCTransferHeuristic
    from chaincluster.heuristics.cosmos.delegation_pattern import DelegationPatternHeuristic
    from chaincluster.heuristics.cosmos.memo_correlation import CosmosMemoHeuristic

    adapter = CosmosSampleAdapter(cfg) if cfg.use_sample_data else CosmosAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(IBCTransferHeuristic())
    engine.register_heuristic(DelegationPatternHeuristic())
    engine.register_heuristic(CosmosMemoHeuristic())


def _setup_near_engine(engine, cfg):
    """Register NEAR adapter and heuristics."""
    from chaincluster.adapters.near import NEARAdapter, NEARSampleAdapter
    from chaincluster.heuristics.near.named_account import NamedAccountHeuristic
    from chaincluster.heuristics.near.function_call import FunctionCallHeuristic
    from chaincluster.heuristics.near.storage_staking import StorageStakingHeuristic

    adapter = NEARSampleAdapter(cfg) if cfg.use_sample_data else NEARAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(NamedAccountHeuristic())
    engine.register_heuristic(FunctionCallHeuristic())
    engine.register_heuristic(StorageStakingHeuristic())


def _setup_sui_engine(engine, cfg):
    """Register Sui adapter and heuristics (object-based model)."""
    from chaincluster.adapters.sui import SuiAdapter, SuiSampleAdapter
    from chaincluster.heuristics.sui.object_ownership import ObjectOwnershipHeuristic
    from chaincluster.heuristics.sui.coin_transfer import SuiCoinTransferHeuristic
    from chaincluster.heuristics.sui.move_interaction import MoveInteractionHeuristic

    adapter = SuiSampleAdapter(cfg) if cfg.use_sample_data else SuiAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(ObjectOwnershipHeuristic())
    engine.register_heuristic(SuiCoinTransferHeuristic())
    engine.register_heuristic(MoveInteractionHeuristic())


def _setup_aptos_engine(engine, cfg):
    """Register Aptos adapter and heuristics."""
    from chaincluster.adapters.aptos import AptosAdapter, AptosSampleAdapter
    from chaincluster.heuristics.aptos.coin_transfer import AptosCoinTransferHeuristic
    from chaincluster.heuristics.aptos.module_interaction import ModuleInteractionHeuristic
    from chaincluster.heuristics.aptos.staking_delegation import AptosStakingHeuristic

    adapter = AptosSampleAdapter(cfg) if cfg.use_sample_data else AptosAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(AptosCoinTransferHeuristic())
    engine.register_heuristic(ModuleInteractionHeuristic())
    engine.register_heuristic(AptosStakingHeuristic())


def _setup_hedera_engine(engine, cfg):
    """Register Hedera adapter and heuristics (hashgraph)."""
    from chaincluster.adapters.hedera import HederaAdapter, HederaSampleAdapter
    from chaincluster.heuristics.hedera.token_association import TokenAssociationHeuristic
    from chaincluster.heuristics.hedera.memo_correlation import HederaMemoHeuristic
    from chaincluster.heuristics.hedera.scheduled_tx import ScheduledTxHeuristic

    adapter = HederaSampleAdapter(cfg) if cfg.use_sample_data else HederaAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(TokenAssociationHeuristic())
    engine.register_heuristic(HederaMemoHeuristic())
    engine.register_heuristic(ScheduledTxHeuristic())


def _setup_algorand_engine(engine, cfg):
    """Register Algorand adapter and heuristics."""
    from chaincluster.adapters.algorand import AlgorandAdapter, AlgorandSampleAdapter
    from chaincluster.heuristics.algorand.asa_transfer import ASATransferHeuristic
    from chaincluster.heuristics.algorand.app_interaction import AppInteractionHeuristic
    from chaincluster.heuristics.algorand.rekey_detection import RekeyDetectionHeuristic

    adapter = AlgorandSampleAdapter(cfg) if cfg.use_sample_data else AlgorandAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(ASATransferHeuristic())
    engine.register_heuristic(AppInteractionHeuristic())
    engine.register_heuristic(RekeyDetectionHeuristic())


def _setup_icp_engine(engine, cfg):
    """Register Internet Computer adapter and heuristics."""
    from chaincluster.adapters.icp import ICPAdapter, ICPSampleAdapter
    from chaincluster.heuristics.icp.canister_interaction import CanisterInteractionHeuristic
    from chaincluster.heuristics.icp.neuron_staking import NeuronStakingHeuristic
    from chaincluster.heuristics.icp.icrc_transfer import ICRCTransferHeuristic

    adapter = ICPSampleAdapter(cfg) if cfg.use_sample_data else ICPAdapter(cfg)
    engine.register_adapter(adapter)

    engine.register_heuristic(CanisterInteractionHeuristic())
    engine.register_heuristic(NeuronStakingHeuristic())
    engine.register_heuristic(ICRCTransferHeuristic())


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------

@main.command()
@click.argument("chain", type=click.Choice(CHAIN_CHOICES, case_sensitive=False))
@click.argument("address")
@click.option("--depth", "-d", default=2, help="Crawl depth")
@click.option("--threshold", "-t", default=0.6, type=float, help="Confidence threshold")
@click.option("--output", "-o", default=None, help="Output file path")
@click.pass_context
def cluster(ctx, chain, address, depth, threshold, output):
    """Cluster addresses starting from a seed address."""
    cfg = ctx.obj["config"]
    cfg.cluster.max_depth = depth
    cfg.cluster.confidence_threshold = threshold
    engine = _setup_engine(cfg, chain)

    chain_id = get_chain_id(chain)
    chain_name = SUPPORTED_CHAINS[chain_id]["name"]
    display = SUPPORTED_CHAINS[chain_id]["display"]

    click.echo(f"Clustering {display} address: {address}")
    click.echo(f"  Depth: {depth} | Threshold: {threshold}")

    result = engine.cluster_address(address, chain_name, depth)

    click.echo(f"\nResults:")
    click.echo(f"  Cluster ID: {result['cluster_id'][:20]}...")
    click.echo(f"  Addresses found: {len(result['addresses'])}")
    click.echo(f"  Evidence records: {result['evidence_count']}")
    click.echo(f"  Transactions processed: {result['tx_count']}")

    for addr in sorted(result["addresses"]):
        click.echo(f"    {addr}")

    if output:
        serializable = {k: list(v) if isinstance(v, set) else v for k, v in result.items()}
        Path(output).write_text(json.dumps(serializable, indent=2))
        click.echo(f"\n  Saved to: {output}")


@main.command()
@click.argument("chain", type=click.Choice(CHAIN_CHOICES, case_sensitive=False))
@click.argument("address")
@click.option("--hops", "-h", default=3, help="Number of hops to trace")
@click.option("--output", "-o", default=None, help="Output file path")
@click.pass_context
def trace(ctx, chain, address, hops, output):
    """Trace fund flows from an address."""
    from chaincluster.core.graph import ClusterGraph

    cfg = ctx.obj["config"]
    engine = _setup_engine(cfg, chain)

    chain_id = get_chain_id(chain)
    chain_name = SUPPORTED_CHAINS[chain_id]["name"]
    display = SUPPORTED_CHAINS[chain_id]["display"]
    adapter = engine.get_adapter(chain_name)

    click.echo(f"Tracing {display} address: {address} ({hops} hops)")

    txs = adapter.get_address_transactions(address, limit=50)
    graph = ClusterGraph()
    graph.build_transaction_graph(txs)
    flows = graph.get_fund_flows(address)

    click.echo(f"\n  Transactions: {len(txs)}")
    click.echo(f"  Incoming flows: {len(flows.get('incoming', []))}")
    click.echo(f"  Outgoing flows: {len(flows.get('outgoing', []))}")

    for flow in flows.get("incoming", [])[:10]:
        click.echo(f"    <- {flow['from_addr'][:20]}...  value={flow['value']:,}")
    for flow in flows.get("outgoing", [])[:10]:
        click.echo(f"    -> {flow['to_addr'][:20]}...  value={flow['value']:,}")

    if output:
        Path(output).write_text(json.dumps(flows, indent=2, default=str))
        click.echo(f"\n  Saved to: {output}")


@main.command()
@click.argument("chain", type=click.Choice(CHAIN_CHOICES, case_sensitive=False))
@click.argument("txid")
@click.pass_context
def detect(ctx, chain, txid):
    """Detect privacy techniques in a transaction."""
    cfg = ctx.obj["config"]
    engine = _setup_engine(cfg, chain)

    chain_id = get_chain_id(chain)
    chain_name = SUPPORTED_CHAINS[chain_id]["name"]
    display = SUPPORTED_CHAINS[chain_id]["display"]
    adapter = engine.get_adapter(chain_name)

    click.echo(f"Analyzing {display} transaction: {txid}")

    tx = adapter.get_transaction(txid)
    if not tx:
        click.echo("Transaction not found.", err=True)
        return

    click.echo(f"  Inputs: {len(tx.get('inputs', []))}")
    click.echo(f"  Outputs: {len(tx.get('outputs', []))}")

    # CoinJoin detection for UTXO chains
    model = get_chain_model(chain_id)
    if model == "utxo":
        from chaincluster.heuristics.bitcoin.coinjoin_detect import CoinJoinDetector
        detector = CoinJoinDetector()
        is_cj, cj_type, confidence = detector.is_coinjoin(tx)
        click.echo(f"  CoinJoin detected: {'Yes' if is_cj else 'No'}")
        if is_cj:
            click.echo(f"    Type: {cj_type}")
            click.echo(f"    Confidence: {confidence:.2f}")

    # Run all heuristics
    proposals = engine._process_transaction(tx, chain_name)
    click.echo(f"  Merge proposals: {len(proposals)}")
    for p in proposals[:5]:
        click.echo(f"    [{p.heuristic}] {p.address_a[:16]}... <-> {p.address_b[:16]}... (conf={p.confidence:.2f})")


@main.command()
@click.argument("chain", type=click.Choice(CHAIN_CHOICES, case_sensitive=False))
@click.argument("address")
@click.option("--format", "-f", "fmt", type=click.Choice(["html", "png", "svg"]), default="html")
@click.option("--output-dir", "-o", default="output", help="Output directory")
@click.pass_context
def visualize(ctx, chain, address, fmt, output_dir):
    """Generate visualizations for an address cluster."""
    from chaincluster.visualization.cluster_graph import ClusterVisualizer
    from chaincluster.visualization.flow_diagram import FlowVisualizer
    from chaincluster.visualization.export import Exporter

    cfg = ctx.obj["config"]
    engine = _setup_engine(cfg, chain)

    chain_id = get_chain_id(chain)
    chain_name = SUPPORTED_CHAINS[chain_id]["name"]
    display = SUPPORTED_CHAINS[chain_id]["display"]
    adapter = engine.get_adapter(chain_name)

    click.echo(f"Generating {fmt.upper()} visualization for {display} address {address}")

    result = engine.cluster_address(address, chain_name)
    txs = adapter.get_address_transactions(address, limit=50)

    exporter = Exporter(output_dir)
    viz = ClusterVisualizer()

    fig = viz.visualize_cluster(result["addresses"], txs, title=f"Cluster: {address[:16]}...")

    if fmt == "html":
        path = exporter.export_html(fig, f"cluster_{address[:8]}")
    elif fmt == "png":
        path = exporter.export_png(fig, f"cluster_{address[:8]}")
    else:
        path = exporter.export_svg(fig, f"cluster_{address[:8]}")

    click.echo(f"  Cluster graph saved to: {path}")

    # Also generate flow diagram
    flow_viz = FlowVisualizer()
    flow_fig = flow_viz.create_sankey(txs, result["addresses"], title=f"Fund Flow: {address[:16]}...")
    flow_path = exporter.export_html(flow_fig, f"flow_{address[:8]}")
    click.echo(f"  Flow diagram saved to: {flow_path}")


@main.command(name="export")
@click.argument("input_file")
@click.option("--format", "-f", "fmt", type=click.Choice(["json", "csv", "graphml"]), default="json")
@click.option("--output", "-o", required=True, help="Output file path")
def export_cmd(input_file, fmt, output):
    """Export cluster results to various formats."""
    import csv as csv_mod

    data = json.loads(Path(input_file).read_text())
    click.echo(f"Exporting {input_file} as {fmt.upper()} to {output}")

    if fmt == "json":
        Path(output).write_text(json.dumps(data, indent=2))
    elif fmt == "csv":
        with open(output, "w", newline="") as f:
            writer = csv_mod.writer(f)
            writer.writerow(["cluster_id", "address"])
            for cluster_id, addrs in data.get("clusters", {}).items():
                for addr in addrs:
                    writer.writerow([cluster_id, addr])

    click.echo(f"  Exported to: {output}")


@main.command()
def chains():
    """List all supported blockchains."""
    click.echo("Supported blockchains:\n")
    click.echo(f"  {'Ticker':<12} {'Name':<25} {'Model':<10}")
    click.echo(f"  {'------':<12} {'----':<25} {'-----':<10}")
    for ticker, info in SUPPORTED_CHAINS.items():
        click.echo(f"  {ticker:<12} {info['display']:<25} {info['model']:<10}")
    click.echo(f"\n  Total: {len(SUPPORTED_CHAINS)} chains")


if __name__ == "__main__":
    main()
