# Security Policy

## Supported Versions

Security fixes are provided for the current public release line.

| Version | Supported |
| --- | --- |
| `0.26.x` | yes |
| `0.25.x` | yes, until `0.26.0` is released |
| `< 0.25` | no (please upgrade) |

## Reporting a Vulnerability

Do not open a public GitHub issue for suspected vulnerabilities.

Email security reports to `security@dagnam.ai` with:

- A description of the issue and affected SDK version
- Reproduction steps or proof of concept, if available
- Impact assessment, including whether credentials, datasets, checkpoints, or
  generated code could be exposed or modified
- Any relevant logs or stack traces with secrets removed

We will acknowledge receipt as soon as practical, investigate privately, and
coordinate a fix and disclosure timeline based on severity.

## Secret Handling

Never include real API keys, presigned dataset URLs, private checkpoint URLs, or
customer data in bug reports, tests, screenshots, logs, or pull requests.

Browser login uses a loopback callback, PKCE and a device key. Keep the sign-in URL private.
Use only trusted API and website URLs. Run `dagnam logout` to revoke the session before
removing it locally. If revocation fails, retry or end the session from Settings.
Revoke leaked API keys separately in Settings.

When the optional `keyring` package has a recommended backend, the login lives in the
system keychain. Otherwise, or when the keychain refuses it, protect `~/.dagnam/credentials.json` like a password.
The SDK creates it with mode 0600 on POSIX. Windows relies on your profile ACLs.
Older installations may have a key in `~/.dagnam/config.json` until the next login.
Keep both files out of version control and logs.
