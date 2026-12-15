from benchflow.deploy.llmd import _llmd_router_httproute_gateway_override


def test_chart_routes_to_the_scoped_gateway():
    assert _llmd_router_httproute_gateway_override("qwen36-35b-offloading-abc123") == (
        "httpRoute.inferenceGatewayName=infra-qwen36-35b-offloading-abc123-inference-gateway"
    )
