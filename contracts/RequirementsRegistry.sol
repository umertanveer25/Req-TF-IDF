// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title RequirementsRegistry
 * @dev Immutable on-chain registry for software specifications and smart contract invariants.
 * Deployed on Avalanche C-Chain / Custom Subnets.
 * Grounded in the ISO/IEC 25010 Software Quality Model and verified via Req-TF-IDF.
 */
contract RequirementsRegistry {

    // ISO/IEC 25010 Quality Characteristics Enum
    enum QualityCategory {
        Functional,         // 0: Core functional business logic
        Security,           // 1: Access control, encryption, authentication (SE)
        Performance,        // 2: Latency, throughput, execution timing (PE)
        FaultTolerance,     // 3: Failover, redundancy, disaster recovery (FT)
        Availability,       // 4: System uptime and operational continuity (A)
        Usability,          // 5: Interface, accessibility, UX (US)
        Scalability,        // 6: Growth, capacity, modular expansion (SC)
        Maintainability,    // 7: Code quality, modularity, technical debt (MN)
        Legal               // 8: Regulatory compliance, licenses, GDPR/HIPAA (L)
    }

    struct RequirementRecord {
        bytes32 specHash;           // Keccak-256 hash of the requirement text
        QualityCategory category;   // Classified ISO/IEC 25010 quality dimension
        uint16 confidenceScore;     // Scaled confidence (e.g. 9850 = 98.50%)
        uint256 blockTimestamp;     // Block timestamp of attestation on Avalanche
        address auditor;            // Address of the attesting node / auditor
        string gitCommitHash;       // Associated source code commit or PR
    }

    // Storage: specHash => RequirementRecord
    mapping(bytes32 => RequirementRecord) public requirements;
    
    // Reverse lookup: list of all registered specification hashes
    bytes32[] public registeredHashes;

    // Authorized auditors mapping (Multi-sig or decentralized oracle nodes)
    mapping(address => bool) public authorizedAuditors;
    address public owner;

    // Events
    event RequirementRegistered(
        bytes32 indexed specHash,
        QualityCategory indexed category,
        uint16 confidenceScore,
        address indexed auditor,
        string gitCommitHash,
        uint256 timestamp
    );

    event BatchRequirementsRegistered(uint256 totalCount, address indexed auditor);
    event AuditorUpdated(address indexed auditor, bool status);

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner can call this function");
        _;
    }

    modifier onlyAuditor() {
        require(authorizedAuditors[msg.sender] || msg.sender == owner, "Caller is not an authorized auditor");
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedAuditors[msg.sender] = true;
    }

    /**
     * @notice Authorize or revoke an auditor node (e.g. Avalanche Validator / CI runner)
     */
    function setAuditor(address _auditor, bool _status) external onlyOwner {
        authorizedAuditors[_auditor] = _status;
        emit AuditorUpdated(_auditor, _status);
    }

    /**
     * @notice Register a single verified requirement on Avalanche C-Chain
     * @param _specHash Keccak-256 hash of requirement sentence
     * @param _category ISO/IEC 25010 category predicted by Req-TF-IDF
     * @param _confidenceScore Confidence score (0 - 10000)
     * @param _gitCommitHash Source repository commit SHA
     */
    function registerRequirement(
        bytes32 _specHash,
        QualityCategory _category,
        uint16 _confidenceScore,
        string calldata _gitCommitHash
    ) public onlyAuditor {
        require(requirements[_specHash].specHash == bytes32(0), "Requirement already registered");

        RequirementRecord memory record = RequirementRecord({
            specHash: _specHash,
            category: _category,
            confidenceScore: _confidenceScore,
            blockTimestamp: block.timestamp,
            auditor: msg.sender,
            gitCommitHash: _gitCommitHash
        });

        requirements[_specHash] = record;
        registeredHashes.push(_specHash);

        emit RequirementRegistered(
            _specHash,
            _category,
            _confidenceScore,
            msg.sender,
            _gitCommitHash,
            block.timestamp
        );
    }

    /**
     * @notice Batch register multiple requirements in a single low-gas transaction on Avalanche
     */
    function batchRegisterRequirements(
        bytes32[] calldata _specHashes,
        QualityCategory[] calldata _categories,
        uint16[] calldata _confidenceScores,
        string calldata _gitCommitHash
    ) external onlyAuditor {
        uint256 len = _specHashes.length;
        require(len == _categories.length && len == _confidenceScores.length, "Array length mismatch");

        for (uint256 i = 0; i < len; i++) {
            if (requirements[_specHashes[i]].specHash == bytes32(0)) {
                requirements[_specHashes[i]] = RequirementRecord({
                    specHash: _specHashes[i],
                    category: _categories[i],
                    confidenceScore: _confidenceScores[i],
                    blockTimestamp: block.timestamp,
                    auditor: msg.sender,
                    gitCommitHash: _gitCommitHash
                });
                registeredHashes.push(_specHashes[i]);

                emit RequirementRegistered(
                    _specHashes[i],
                    _categories[i],
                    _confidenceScores[i],
                    msg.sender,
                    _gitCommitHash,
                    block.timestamp
                );
            }
        }

        emit BatchRequirementsRegistered(len, msg.sender);
    }

    /**
     * @notice Verifies whether a requirement specification hash is registered and compliant
     */
    function verifyRequirement(bytes32 _specHash) external view returns (
        bool isRegistered,
        QualityCategory category,
        uint16 confidenceScore,
        uint256 timestamp,
        address auditor,
        string memory gitCommitHash
    ) {
        RequirementRecord memory r = requirements[_specHash];
        if (r.specHash == bytes32(0)) {
            return (false, QualityCategory.Functional, 0, 0, address(0), "");
        }
        return (true, r.category, r.confidenceScore, r.blockTimestamp, r.auditor, r.gitCommitHash);
    }

    /**
     * @notice Checks if an invariant belongs to an expected safety category (e.g. Security)
     */
    function isCompliant(bytes32 _specHash, QualityCategory _expectedCategory) external view returns (bool) {
        RequirementRecord memory r = requirements[_specHash];
        return (r.specHash != bytes32(0) && r.category == _expectedCategory);
    }

    /**
     * @notice Returns total number of registered requirements on Avalanche
     */
    function getTotalRequirementsCount() external view returns (uint256) {
        return registeredHashes.length;
    }
}
