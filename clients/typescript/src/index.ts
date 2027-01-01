// Public entry point of @openmed/rest-client.
//
// `rest.generated.ts` is rendered from docs/api/openapi.json and holds the
// `OpenMedClient` class (one method per OpenAPI operation) and every request,
// response and component type. `runtime.ts` holds the hand-written transport,
// error envelope, NDJSON reader and workflow polling that the generated
// methods call. Regenerate the client with `npm run generate`.
export * from "./rest.generated.js";

export {
  DEFAULT_MAX_STREAM_EVENT_BYTES,
  EventStream,
  OpenMedApiError,
  type FetchLike,
  type JsonObject,
  type OpenMedClientOptions,
  type OpenMedErrorEnvelope,
  type OpenMedValidationDetail,
  type RequestOptions,
  type StreamEvent,
} from "./runtime.js";

export {
  WorkflowClientError,
  parseWorkflowResponse,
  type WorkflowEffect,
  type WorkflowMutationOptions,
  type WorkflowMutationOutcome,
  type WorkflowOutcome,
  type WorkflowPhase,
  type WorkflowPollOptions,
  type WorkflowReadOptions,
  type WorkflowSnapshot,
} from "./workflow-client.js";

export {
  JOURNEY_WORKFLOW_RESOURCE_TYPES,
  type JourneyResourcePage,
  type JourneyResourceQuery,
  type JourneyResourceState,
  type JourneyResourceType,
  type JourneyWorkflowName,
  type JourneyWorkflowQuery,
} from "./journey-workflows.generated.js";
