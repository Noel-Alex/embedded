# GL.iNet Beryl AX (MT3000) — Router Setup Guide

This guide configures the GL.iNet Beryl AX as a secure IoT gateway with WireGuard VPN for encrypted federated learning traffic.

## 1. Initial Router Setup

1. Connect to the router via Ethernet or its default Wi-Fi (GL-MT3000-xxx)
2. Access the admin panel: `http://192.168.8.1`
3. Set an admin password
4. Configure WAN: connect to your upstream internet (Wi-Fi repeater, Ethernet, or Tethering)

## 2. Assign Static IP Addresses

Navigate to **NETWORK → LAN → Static IP Binding**:

| Device | MAC Address | Static IP |
|--------|-------------|-----------|
| Raspberry Pi 5 | (find with `ip link show`) | `192.168.8.100` |
| Laptop Server | (find with `ipconfig` / `ip addr`) | `192.168.8.101` |

## 3. Configure WireGuard VPN Server

The Beryl AX has built-in WireGuard support via its admin panel:

1. Go to **VPN → WireGuard Server**
2. **Enable** the WireGuard server
3. Set the listen port: `51820`
4. Set the VPN subnet: `10.0.0.0/24`
5. **Add peers**:

### Peer 1: Raspberry Pi
- **Name**: `pi-edge-node-1`
- **Allowed IPs**: `10.0.0.2/32`
- Download/copy the client configuration to the Pi

### Peer 2: Laptop Server
- **Name**: `laptop-fl-server`
- **Allowed IPs**: `10.0.0.1/32`
- Download/copy the client configuration to the laptop

## 4. Firewall Rules

By default, GL.iNet allows LAN-to-LAN traffic. Ensure:

1. Go to **FIREWALL → Open Ports on Router**
2. The Pi and Laptop can communicate on ports:
   - `8080` (TCP) — Flower FL server
   - `51820` (UDP) — WireGuard (already open by default)
3. **Block** external access to port 8080 (FL traffic stays on LAN/VPN)

## 5. Alternative: Direct WireGuard (No Router VPN)

If you prefer to run WireGuard directly between the Pi and Laptop:

1. **Skip** the router WireGuard setup
2. Use the configs in `deploy/wireguard/wg0-pi.conf` and `wg0-server.conf`
3. Generate keys on each device:
   ```bash
   wg genkey | tee privatekey | wg pubkey > publickey
   ```
4. Exchange public keys and update the configs
5. Start WireGuard:
   ```bash
   sudo wg-quick up wg0
   ```

## 6. Verify Connectivity

```bash
# From Pi (10.0.0.2):
ping 10.0.0.1     # Should reach laptop

# From Laptop (10.0.0.1):
ping 10.0.0.2     # Should reach Pi

# Check WireGuard status:
sudo wg show
```

## 7. Hardening (Optional)

- **Disable Wi-Fi WPS** on the router
- **Enable** GL.iNet's built-in **AdGuard Home** for DNS-level security
- Keep router firmware updated via **SYSTEM → Upgrade**
- Use the **GL.iNet mobile app** for monitoring
